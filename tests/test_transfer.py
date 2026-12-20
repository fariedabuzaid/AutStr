"""The word-to-tree transfer: `to_tree_presentation` against the word engine.

References: the word engine itself (every sentence and every free-variable
membership must agree on the transferred presentation), brute-force
membership of chain trees against the DFA on all short words, and the
codec round trip on all words. The marker root makes the transfer total, so
the tests lean on elements encoded by the empty word (the empty set of MSO0).
"""
import itertools
import pickle
import random

import numpy as np
import pytest
from nltk.sem import logic

from autstr.arithmetic import BuechiArithmetic, BuechiArithmeticZ
from autstr.powerset import MSO0
from autstr.sparse_automata import SparseDFA
from autstr.sparse_tree_automata import Tree, convolve_trees, tree_to_arrays
from autstr.transfer import (
    MarkedChainCodec, fresh_marker, to_tree_presentation,
)
from autstr.utils.logic import get_free_elementary_vars
from autstr.utils.tree_automata_tools import (
    from_string_dfa, string_chain, string_chain_word,
)
from test_tree_presentations import random_sdfa


def all_words(alphabet, max_len):
    for n in range(max_len + 1):
        yield from itertools.product(alphabet, repeat=n)


def word_member(dfa, words, pad='*'):
    """Word engine: padded positionwise convolution through the DFA."""
    length = max(len(w) for w in words)
    padded = [list(w) + [pad] * (length - len(w)) for w in words]
    return dfa.accepts([tuple(w[i] for w in padded) for i in range(length)])


def tree_member(sta, trees, pad='*'):
    """Tree engine, padding explicitly with the presentation's padding."""
    conv = convolve_trees(trees, sta.base_alphabet_frozen, pad)
    return sta.accepts(tree_to_arrays(conv, sta.base_alphabet_frozen,
                                      sta.symbol_arity))


# ====================================================================
# Marker and chains
# ====================================================================

class TestMarker:
    def test_marker_never_sorts_before_padding(self):
        for alphabet in ({'0', '1', '*'}, {'*', 'a', 'b'}, {0, 1, 2},
                         {'#', '*', '0'}):
            marker = fresh_marker(alphabet, '*' if '*' in alphabet else None)
            assert marker not in alphabet
            assert marker > min(alphabet)

    def test_bad_marker_rejected(self):
        with pytest.raises(ValueError):
            to_tree_presentation(MSO0(), marker='1')
        with pytest.raises(ValueError):
            to_tree_presentation(MSO0(), marker='#')      # sorts before '*'

    def test_chain_word_round_trip_all_short_words(self):
        for word in all_words('01', 5):
            for marker in (None, '#'):
                if marker is None and not word:
                    with pytest.raises(ValueError):
                        string_chain(word)
                    continue
                tree = string_chain(word, marker)
                assert string_chain_word(tree, marker) == list(word)

    def test_empty_word_is_the_marker_node(self):
        assert string_chain([], '#') == Tree('#')

    def test_non_chains_rejected(self):
        with pytest.raises(ValueError):
            string_chain_word(Tree('#', Tree('0', None, Tree('1'))), '#')
        with pytest.raises(ValueError):
            string_chain_word(Tree('0', Tree('1')), '#')


# ====================================================================
# from_string_dfa against the DFA
# ====================================================================

class TestFromStringDfa:
    def test_marked_membership_matches_dfa_on_all_short_words(self):
        rng = random.Random(3)
        for trial in range(12):
            dfa = random_sdfa(rng, max_symbols=3)
            m = len(dfa.base_alphabet)
            marker = m                                  # sorts last
            tree = from_string_dfa(dfa, marker=marker)
            for word in all_words(range(m), 5):         # includes the empty word
                want = bool(dfa.is_accepting[dfa.compute(list(word))])
                assert tree.accepts(string_chain(word, marker)) == want, \
                    (trial, word)

    def test_unmarked_agrees_with_marked_on_nonempty_words(self):
        rng = random.Random(4)
        for trial in range(10):
            dfa = random_sdfa(rng, max_symbols=3)
            m = len(dfa.base_alphabet)
            plain = from_string_dfa(dfa)
            marked = from_string_dfa(dfa, marker=m)
            for word in all_words(range(m), 4):
                if word:
                    assert plain.accepts(string_chain(word)) == \
                        marked.accepts(string_chain(word, m))

    def test_marker_costs_one_state(self):
        rng = random.Random(5)
        for _ in range(10):
            dfa = random_sdfa(rng, max_symbols=3)
            plain = from_string_dfa(dfa)
            marked = from_string_dfa(dfa, marker=len(dfa.base_alphabet))
            assert marked.num_states == plain.num_states + 1

    def test_marker_must_be_fresh(self):
        dfa = random_sdfa(random.Random(0))
        with pytest.raises(ValueError):
            from_string_dfa(dfa, marker=0)

    def test_state_count_on_symbol_independent_dfa(self):
        # A cycle that ignores its letter: the pre-image of {p} is {p - 1}.
        # Interning the fold's accumulators would register ~n^2/2 sets; only
        # the n completed pre-images (plus the dead sink) may become states.
        n, m = 40, 2
        ex_syms = np.full((n, 1), -1, dtype=np.int32)
        ex_states = np.full((n, 1), -1, dtype=np.int32)
        defaults = np.array([(q + 1) % n for q in range(n)], dtype=np.int32)
        dfa = SparseDFA(n, defaults, ex_syms, ex_states,
                        np.arange(n) == 0, 0, 1, set(range(m)))
        tree = from_string_dfa(dfa)
        assert tree.num_states <= n + 1
        marked = from_string_dfa(dfa, marker=m)
        assert marked.num_states <= n + 2
        for length in range(2 * n + 2):
            word = [0, 1] * length
            word = word[:length]
            want = bool(dfa.is_accepting[dfa.compute(word)])
            assert marked.accepts(string_chain(word, m)) == want


# ====================================================================
# The transfer: word engine versus tree engine
# ====================================================================

@pytest.fixture(scope='module')
def mso0():
    return MSO0()


@pytest.fixture(scope='module')
def mso0_tree(mso0):
    return to_tree_presentation(mso0)


@pytest.fixture(scope='module')
def nat():
    return BuechiArithmetic()


@pytest.fixture(scope='module')
def nat_tree(nat):
    return to_tree_presentation(nat)


@pytest.fixture(scope='module')
def integers():
    return BuechiArithmeticZ()


@pytest.fixture(scope='module')
def integers_tree(integers):
    return to_tree_presentation(integers)


NAT_SENTENCES = [
    'exists x.(all y.(not Lt(x,y)))',              # greatest element: False
    'exists x.(all y.(not Lt(y,x)))',              # least element: True
    'all x.exists y.Lt(x,y)',
    'all x.exists y.(Lt(x,y) & Lt(y,x))',
    'exists x.exists y.exists z.(A(x,y,z) & Lt(x,y) & Lt(y,z))',
    'all x.all y.exists z.A(x,y,z)',
]
INT_SENTENCES = [
    'exists x.(all y.(not Lt(x,y)))',
    'exists x.(all y.(not Lt(y,x)))',
    'all x.exists y.Lt(x,y)',
    'all x.exists y.Neg(x,y)',
    'exists x.exists y.(A(x,y,x) & Lt(x,y))',
]
MSO0_SENTENCES = [
    'exists x.(all y.Subset(x,y))',                # the least set: True (empty)
    'exists x.(all y.Subset(y,x))',                # a greatest set: False
    'exists x.(Sing(x) & all y.(Sing(y) -> Subset(x,y)))',
    'all x.exists y.(Subset(x,y) & not Subset(y,x))',
    'all x.all y.exists z.(Union(x,y,z))',
    'exists x.exists y.(Subset(x,y) & Subset(y,x) & not Eq_set(x,y))',
]

NAT_FREE = ['Lt(x,y)', 'exists z.(Lt(x,z) & Lt(z,y))', 'A(x,y,z)',
            'all u.(Lt(u,x) -> Lt(u,y))']
INT_FREE = ['Lt(x,y)', 'exists z.(Lt(x,z) & Lt(z,y))', 'Neg(x,y)',
            'A(x,y,z)']
MSO0_FREE = ['Subset(x,y)', 'all z.(Subset(x,z))',
             'exists z.(Subset(x,z) & Subset(z,y) & not Subset(y,z))',
             'Union(x,y,z)', 'Sing(x)']


def agree_on_formula(word_pres, tree_pres, formula, values_by_var):
    """Free-variable membership of `formula` over a grid of element words."""
    word_dfa = word_pres.evaluate(formula)
    tree_sta = tree_pres.evaluate(formula)
    free = sorted(values_by_var)
    pad = word_pres.padding_symbol
    for combo in itertools.product(*(values_by_var[v] for v in free)):
        want = word_member(word_dfa, list(combo), pad)
        got = tree_member(tree_sta, [string_chain(w, tree_pres.marker)
                                     for w in combo], pad)
        assert got == want, (formula, combo)


class TestSentences:
    @pytest.mark.parametrize('phi', NAT_SENTENCES)
    def test_naturals(self, nat, nat_tree, phi):
        assert nat_tree.check(phi) == nat.check(phi)

    @pytest.mark.parametrize('phi', INT_SENTENCES)
    def test_integers(self, integers, integers_tree, phi):
        assert integers_tree.check(phi) == integers.check(phi)

    @pytest.mark.parametrize('phi', MSO0_SENTENCES)
    def test_mso0(self, mso0, mso0_tree, phi):
        assert mso0_tree.check(phi) == mso0.check(phi)

    def test_least_set_needs_the_empty_word(self, mso0, mso0_tree):
        phi = 'exists x.(all y.Subset(x,y))'
        assert mso0.check(phi) is True
        assert mso0_tree.check(phi) is True

    def test_relation_holding_only_of_empty_tuples(self, mso0):
        # Empty(x): the least set; Both(x, y): both are empty. Each holds of
        # the empty word only, so a transfer that drops epsilon loses them.
        mso0 = MSO0()
        mso0.update(Empty='all y.Subset(x,y)')
        mso0.update(Both='Empty(x) & Empty(y)')
        tree = to_tree_presentation(mso0)
        sentences = [
            'exists x.Empty(x)',
            'all x.(Empty(x) -> Subset(x,x))',
            'exists x.exists y.Both(x,y)',
            'exists x.exists y.(Both(x,y) & Eq_set(x,y))',
            'exists x.(Sing(x) & Empty(x))',
            'exists x.exists y.(Sing(y) & Both(x,y))',
            'exists x.(Empty(x) & all y.(Empty(y) -> Eq_set(x,y)))',
            'all x.exists y.(Empty(y) & Subset(y,x))',
        ]
        for phi in sentences:
            assert tree.check(phi) == mso0.check(phi), phi
        assert tree.check('exists x.exists y.Both(x,y)') is True
        # Both has exactly the pair (empty, empty)
        empty = string_chain([], tree.marker)
        assert tree_member(tree.automata['Both'], [empty, empty])
        assert not tree_member(tree.automata['Both'],
                               [empty, string_chain(['1'], tree.marker)])


class TestDeferredRelations:
    """A relation the source has not built stays unbuilt through the transfer
    (issue #66) and is converted on first use; answers are the word engine's."""

    @staticmethod
    def make_source():
        built = []
        source = MSO0()
        reference = MSO0()
        reference.update(Empty='all y.Subset(x,y)')

        def build():
            built.append('Empty')
            return source._build_automaton(
                logic.Expression.fromstring('all y.Subset(x,y)'))
        source._declare_deferred({'Empty': build})
        return source, reference, built

    def test_not_built_until_used(self):
        source, _, built = self.make_source()
        tree = to_tree_presentation(source)
        assert built == []
        assert 'Empty' not in tree.automata
        assert 'Empty' in tree.get_relation_symbols()
        # a query that does not mention it leaves it alone
        assert tree.check('exists x.Sing(x)')
        assert built == [] and 'Empty' not in tree.automata
        # one that does builds it, once
        assert tree.check('exists x.Empty(x)')
        assert built == ['Empty'] and 'Empty' in tree.automata
        tree.check('exists x.Empty(x)')
        assert built == ['Empty']

    def test_answers_unchanged(self):
        source, reference, _ = self.make_source()
        tree = to_tree_presentation(source)
        eager = to_tree_presentation(reference)
        for phi in ['exists x.Empty(x)', 'all x.(Empty(x) -> Subset(x,x))',
                    'exists x.(Sing(x) & Empty(x))',
                    'all x.exists y.(Empty(y) & Subset(y,x))']:
            assert tree.check(phi) == reference.check(phi) == eager.check(phi)
        empty = string_chain([], tree.marker)
        assert tree_member(tree.automata['Empty'], [empty])
        assert not tree_member(tree.automata['Empty'],
                               [string_chain(['1'], tree.marker)])
        assert tree.automata['Empty'].num_states == \
            eager.automata['Empty'].num_states

    def test_materialize_and_restriction(self):
        source, _, built = self.make_source()
        assert to_tree_presentation(source, relations=['Subset']) \
            .get_relation_symbols() == ['U', 'Subset']
        assert built == []
        tree = to_tree_presentation(source)
        tree.materialize()
        assert built == ['Empty'] and 'Empty' in tree.automata


class TestFreeVariables:
    def test_naturals(self, nat, nat_tree):
        words = [tuple(nat.encode(n)) for n in (0, 1, 2, 3, 5, 6, 31, 32)]
        for phi in NAT_FREE:
            free = get_free_elementary_vars(logic.Expression.fromstring(phi))
            agree_on_formula(nat, nat_tree, phi,
                             {v: words[:5] if len(free) > 2 else words
                              for v in free})

    def test_integers(self, integers, integers_tree):
        words = [tuple(integers.encode(n)) for n in (-5, -2, -1, 0, 1, 3, 4)]
        for phi in INT_FREE:
            free = get_free_elementary_vars(logic.Expression.fromstring(phi))
            agree_on_formula(integers, integers_tree, phi,
                             {v: words[:5] for v in free})

    def test_mso0_including_the_empty_set(self, mso0, mso0_tree):
        sets = [(), ('1',), ('0', '1'), ('1', '1'), ('1', '0', '1')]
        assert () in sets
        for phi in MSO0_FREE:
            free = get_free_elementary_vars(logic.Expression.fromstring(phi))
            agree_on_formula(mso0, mso0_tree, phi,
                             {v: sets[:4] for v in free})

    def test_relation_memberships_all_short_set_words(self, mso0, mso0_tree):
        # Subset and Union over every canonical word of length <= 3 (the
        # canonical form has no trailing zero), empty set included.
        sets = [w for w in all_words('01', 3) if not w or w[-1] == '1']
        for name, arity in (('Subset', 2), ('Sing', 1)):
            dfa, sta = mso0.automata[name], mso0_tree.automata[name]
            for combo in itertools.product(sets, repeat=arity):
                trees = [string_chain(w, mso0_tree.marker) for w in combo]
                assert tree_member(sta, trees) == word_member(dfa, list(combo))


# ====================================================================
# SparseTreeAutomaton.accepts pads with the first letter of the alphabet
# ====================================================================

class TestUnequalLengths:
    def test_mso0_subset_direct_accepts(self, mso0, mso0_tree):
        enc = mso0_tree.codec.encode
        sta = mso0_tree.automata['Subset']
        assert sta.accepts(enc([]), enc(['1']))             # {} in {0}
        assert not sta.accepts(enc(['1']), enc([]))
        sets = [w for w in all_words('01', 3) if not w or w[-1] == '1']
        for a, b in itertools.product(sets, repeat=2):
            want = word_member(mso0.automata['Subset'], [a, b])
            assert sta.accepts(enc(a), enc(b)) == want, (a, b)

    def test_naturals_lt_direct_accepts(self, nat, nat_tree):
        enc = nat_tree.codec.encode
        sta = nat_tree.automata['Lt']
        assert sta.accepts(enc(nat.encode(0)), enc(nat.encode(5)))
        assert not sta.accepts(enc(nat.encode(5)), enc(nat.encode(0)))
        for a, b in itertools.product(range(0, 40, 3), repeat=2):
            want = word_member(nat.automata['Lt'],
                               [nat.encode(a), nat.encode(b)])
            assert sta.accepts(enc(nat.encode(a)), enc(nat.encode(b))) == want

    def test_marker_sorts_after_padding(self, mso0_tree, nat_tree,
                                        integers_tree):
        for tree in (mso0_tree, nat_tree, integers_tree):
            assert sorted(tree.base_alphabet)[0] == tree.padding_symbol


# ====================================================================
# Codecs
# ====================================================================

class TestCodec:
    def test_word_codec_round_trips_all_words(self):
        codec = MarkedChainCodec('#')
        for word in all_words('01*', 5):
            assert codec.decode(codec.encode(list(word))) == list(word)

    def test_every_value_round_trips(self, mso0_tree, nat_tree, integers_tree):
        codec = nat_tree.default_signature().codec
        for n in range(200):
            assert codec.decode(codec.encode(n)) == n
        codec = integers_tree.default_signature().codec
        for n in range(-100, 100):
            assert codec.decode(codec.encode(n)) == n
        codec = mso0_tree.default_signature().codec
        assert codec.encode(set()) == Tree(mso0_tree.marker)
        for bits in all_words('01', 6):
            value = {i for i, b in enumerate(bits) if b == '1'}
            assert codec.decode(codec.encode(value)) == value

    def test_symbolic_layer_on_transferred_mso0(self, mso0_tree):
        x, y = mso0_tree.symbolic().vars("x y")
        assert (set(), {0}) in x.subset(y)
        assert ({0, 2}, {0, 1, 2}) in x.subset(y)
        assert not ({0, 1}, {0}) in x.subset(y)


class TestDeferredRelationsInUpdatesAndPickling:
    """Review of #68: formula updates may mention a relation that is still
    deferred (on either engine), and a transferred presentation with deferred
    relations pickles whenever its source does, before and after
    `materialize`."""

    @staticmethod
    def source():
        source = MSO0()
        # a formula-string definition, so the source itself pickles
        source._declare_deferred({'Empty': 'all y.Subset(x,y)'})
        return source

    def test_word_update_over_a_deferred_relation(self):
        word = self.source()
        word.update(Alias='Empty(x)')
        assert word.check('exists x.Alias(x)')
        assert not word.check('exists x.(Alias(x) & Sing(x))')

    def test_tree_update_over_a_deferred_relation(self):
        tree = to_tree_presentation(self.source())
        assert 'Empty' not in tree.automata
        tree.update(Alias='Empty(x)')
        assert tree.check('exists x.Alias(x)')
        assert not tree.check('exists x.(Alias(x) & Sing(x))')

    def test_temporary_updates_over_a_deferred_relation(self):
        word, tree = self.source(), to_tree_presentation(self.source())
        phi = logic.Expression.fromstring('exists x.(Alias(x) & Sing(x))')
        for pres in (word, tree):
            assert pres.check_updated(phi, {'Alias': 'Empty(x)'}) is False
            assert pres.check_updated(phi, {'Alias': 'Sing(x)'}) is True

    def test_pickles_before_and_after_materialize(self):
        tree = to_tree_presentation(self.source())
        for _ in range(2):
            copy = pickle.loads(pickle.dumps(tree))
            assert copy.check('exists x.Empty(x)')
            assert not copy.check('exists x.(Empty(x) & Sing(x))')
            tree.materialize()
