"""Cayley-graph-automatic groups, tested against the group law itself.

Each built-in group is checked against an independent model of its
multiplication (free reduction, vector addition, the wreath-product law): the
multiplier automata must contain exactly the pairs ``(u, v)`` with
``ν(u)·x = ν(v)``. Deliberately broken automata must fail the axiom checks.
"""
import itertools
import random

import pytest

from autstr.cayley_automatic import (CayleyAutomaticGroup,
                                     cayley_automatic_group, free_abelian_group,
                                     free_group, heisenberg_group,
                                     lamplighter_group)
from autstr.utils.automata_tools import partial_dfa

PAD = '*'


def accepts(group, name, u, v):
    return group.raw.relation(name).accepts(group._columns(u, v))


# ---------------------------------------------------------------------------
# free groups
# ---------------------------------------------------------------------------

INV = {'a': 'A', 'A': 'a', 'b': 'B', 'B': 'b'}


def reduce_word(word):
    out = []
    for c in word:
        if out and out[-1] == INV[c]:
            out.pop()
        else:
            out.append(c)
    return out


def reduced_words(max_len, letters='aAbB'):
    words = [[]]
    frontier = [[]]
    for _ in range(max_len):
        frontier = [w + [c] for w in frontier for c in letters
                    if not w or w[-1] != INV[c]]
        words += frontier
    return words


@pytest.fixture(scope='module')
def F2():
    return free_group(2)


class TestFreeGroup:
    def test_language_is_the_reduced_words(self, F2):
        for w in itertools.chain.from_iterable(
                itertools.product('aAbB', repeat=k) for k in range(5)):
            assert F2.in_language(list(w)) == (reduce_word(w) == list(w))

    def test_multipliers_against_free_reduction(self, F2):
        short, longer = reduced_words(3), reduced_words(4)
        for x in 'aAbB':
            for u in short:
                target = reduce_word(u + [x])
                for v in longer:
                    assert accepts(F2, f'E_{x}', u, v) == (v == target), (u, x, v)

    def test_multiply_against_free_reduction(self, F2):
        for u in reduced_words(5):
            for x in 'aAbB':
                assert F2.multiply(u, x) == reduce_word(u + [x])

    def test_evaluate_word(self, F2):
        rng = random.Random(1)
        for _ in range(30):
            gens = [rng.choice('aAbB') for _ in range(12)]
            assert F2.evaluate_word(gens) == reduce_word(gens)

    def test_word_problem(self, F2):
        assert F2.word_problem(list('abA'), list('abA'))
        assert not F2.word_problem(list('abA'), list('b'))
        assert F2.word_problem([], [])

    def test_axioms(self, F2):
        report = F2.check_group_axioms()
        assert all(report.values()), [k for k, v in report.items() if not v]
        assert F2.axioms_hold()

    def test_fo_facts(self, F2):
        assert not F2.is_abelian()
        assert not F2.commute('a', 'b')
        for n in range(1, 5):
            assert not F2.order_divides('a', n)       # torsion free
        assert F2.word_is_identity(['a', 'A'])
        assert F2.word_is_identity([])
        assert not F2.word_is_identity(list('abAB'))

    def test_cayley_graph_is_symmetric(self, F2):
        assert F2.graph().is_symmetric()
        assert not F2.graph('a').is_symmetric()       # directed edges

    def test_higher_rank_and_bounds(self):
        F3 = free_group(3)
        assert F3.multiply(list('cA'), 'a') == ['c']
        assert F3.axioms_hold()
        with pytest.raises(ValueError):
            free_group(0)


# ---------------------------------------------------------------------------
# free abelian groups
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def Z2():
    return free_abelian_group(2)


STEP = {'a': (1, 0), 'A': (-1, 0), 'b': (0, 1), 'B': (0, -1)}


class TestFreeAbelian:
    def test_codec_roundtrip_and_language(self, Z2):
        codec = Z2.codec
        for p in itertools.product(range(-4, 5), repeat=2):
            word = codec.encode(p)
            assert Z2.in_language(word)
            assert codec.decode(word) == p

    def test_language_is_exactly_the_encodings(self, Z2):
        letters = ['00', '0+', '0-', '+0', '-0', '++', '+-', '-+', '--']
        encoded = {tuple(Z2.codec.encode(p))
                   for p in itertools.product(range(-3, 4), repeat=2)}
        for k in range(4):
            for w in itertools.product(letters, repeat=k):
                assert Z2.in_language(list(w)) == (w in encoded)

    def test_multipliers_against_vector_addition(self, Z2):
        points = list(itertools.product(range(-3, 4), repeat=2))
        for x, (dx, dy) in STEP.items():
            for p in points:
                target = (p[0] + dx, p[1] + dy)
                for q in points:
                    assert accepts(Z2, f'E_{x}', Z2.codec.encode(p),
                                   Z2.codec.encode(q)) == (q == target), (p, x, q)

    def test_multiply_beyond_the_grid(self, Z2):
        for p in itertools.product(range(-5, 6), repeat=2):
            for x, (dx, dy) in STEP.items():
                v = Z2.multiply(Z2.codec.encode(p), x)
                assert Z2.codec.decode(v) == (p[0] + dx, p[1] + dy)

    def test_axioms(self, Z2):
        report = Z2.check_group_axioms()
        assert all(report.values()), [k for k, v in report.items() if not v]

    def test_fo_facts(self, Z2):
        assert Z2.is_abelian()
        assert Z2.commute('a', 'b')
        assert not Z2.order_divides('a', 3)
        assert Z2.word_is_identity(list('abAB'))
        assert not Z2.word_is_identity(list('aab'))

    def test_rank_one_is_the_integers(self):
        Z = free_abelian_group(1)
        assert Z.axioms_hold()
        assert Z.codec.decode(Z.evaluate_word(list('aaaAA'))) == (1,)


# ---------------------------------------------------------------------------
# the lamplighter group
# ---------------------------------------------------------------------------

def lamp_mul(element, g):
    """Right multiplication by a generator in (⊕_ℤ ℤ₂) ⋊ ℤ — the group law,
    ``(f,p)(f',q) = (f Δ (f'+p), p+q)``, specialised to a = ({0},0),
    t = (∅,1), T = (∅,-1)."""
    lit, p = element
    if g == 'a':
        return (lit ^ {p}, p)
    return (lit, p + (1 if g == 't' else -1))


def lamp_elements(radius, pos):
    out = []
    for mask in range(1 << (2 * radius + 1)):
        lit = frozenset(i - radius for i in range(2 * radius + 1)
                        if mask >> i & 1)
        out += [(lit, p) for p in range(-pos, pos + 1)]
    return out


@pytest.fixture(scope='module')
def lamp():
    return lamplighter_group()


class TestLamplighter:
    def test_codec_and_language(self, lamp):
        for e in lamp_elements(2, 3):
            word = lamp.codec.encode(e)
            assert lamp.in_language(word)
            assert lamp.codec.decode(word) == (e[0], e[1])

    def test_language_words_are_encodings(self, lamp):
        letters = [f'{a}{b}{c}' for a in '01' for b in '01' for c in 'NRL']
        for k in range(1, 4):
            for w in itertools.product(letters, repeat=k):
                if lamp.in_language(list(w)):
                    assert list(w) == lamp.codec.encode(lamp.codec.decode(w))

    def test_multipliers_exact_on_small_elements(self, lamp):
        elements = lamp_elements(1, 1)
        for g in 'atT':
            for e in elements:
                target = lamp_mul(e, g)
                for f in elements:
                    assert accepts(lamp, f'E_{g}', lamp.codec.encode(e),
                                   lamp.codec.encode(f)) == (f == target), (e, g, f)

    def test_multipliers_positive_on_larger_elements(self, lamp):
        for e in lamp_elements(3, 4):
            for g in 'atT':
                assert accepts(lamp, f'E_{g}', lamp.codec.encode(e),
                               lamp.codec.encode(lamp_mul(e, g)))

    def test_evaluate_word_against_group_law(self, lamp):
        rng = random.Random(7)
        for _ in range(40):
            gens = [rng.choice('atT') for _ in range(14)]
            e = (frozenset(), 0)
            for g in gens:
                e = lamp_mul(e, g)
            assert lamp.codec.decode(lamp.evaluate_word(gens)) == e

    def test_axioms(self, lamp):
        report = lamp.check_group_axioms()
        assert all(report.values()), [k for k, v in report.items() if not v]

    def test_fo_facts(self, lamp):
        assert not lamp.is_abelian()
        assert lamp.order_divides('a', 2)              # torsion
        assert not lamp.order_divides('a', 1)
        for n in range(1, 4):
            assert not lamp.order_divides('t', n)
        assert lamp.word_is_identity(list('tT'))
        # a commutes with its conjugate t a T (lamps commute)
        assert lamp.word_is_identity(list('a' + 'taT' + 'a' + 'taT'))
        assert not lamp.word_is_identity(list('atT'))


# ---------------------------------------------------------------------------
# the Heisenberg group
# ---------------------------------------------------------------------------

HGEN = {'x': (1, 0, 0), 'X': (-1, 0, 0), 'y': (0, 1, 0), 'Y': (0, -1, 0),
        'z': (0, 0, 1), 'Z': (0, 0, -1)}


def mat(t):
    a, b, c = t
    return [[1, a, c], [0, 1, b], [0, 0, 1]]


def matmul(m, n):
    return [[sum(m[i][k] * n[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)]


def mat_mul(t, g):
    """Right multiplication by a generator through the 3x3 matrices."""
    m = matmul(mat(t), mat(HGEN[g]))
    return (m[0][1], m[1][2], m[0][2])


@pytest.fixture(scope='module')
def heis():
    return heisenberg_group()


class TestHeisenberg:
    def test_codec_roundtrip_and_language(self, heis):
        for p in itertools.product(range(-9, 10), repeat=3):
            word = heis.codec.encode(p)
            assert heis.in_language(word)
            assert heis.codec.decode(word) == p
        assert heis.codec.encode((0, 0, 0)) == ['000'] == heis.identity
        assert heis.codec.encode((-1, 0, 0)) == ['100']
        assert heis.codec.encode((2, 0, 0)) == ['000', '100', '000']

    def test_language_is_exactly_the_encodings(self, heis):
        cols = [''.join(c) for c in itertools.product('01', repeat=3)]
        for k in range(0, 4):
            for w in itertools.product(cols, repeat=k):
                ok = heis.in_language(list(w))
                if k == 0:
                    assert not ok
                else:
                    assert ok == (list(w) == heis.codec.encode(
                        heis.codec.decode(w)))

    def test_multipliers_exact_on_small_elements(self, heis):
        pts = list(itertools.product(range(-3, 4), repeat=3))
        enc = {p: heis.codec.encode(p) for p in pts}
        for g in HGEN:
            for p in pts:
                target = mat_mul(p, g)
                for q in pts:
                    assert accepts(heis, f'E_{g}', enc[p], enc[q]) == \
                        (q == target), (p, g, q)

    def test_multiply_against_matrices(self, heis):
        for p in itertools.product(range(-4, 5), repeat=3):
            for g in HGEN:
                v = heis.multiply(heis.codec.encode(p), g)
                assert heis.codec.decode(v) == mat_mul(p, g), (p, g)
                assert v == heis.codec.encode(mat_mul(p, g))

    def test_word_problem_against_matrices(self, heis):
        rng = random.Random(5)
        for _ in range(60):
            w1 = [rng.choice('xXyYzZ') for _ in range(rng.randint(0, 12))]
            w2 = [rng.choice('xXyYzZ') for _ in range(rng.randint(0, 12))]
            e1 = e2 = (0, 0, 0)
            for g in w1:
                e1 = mat_mul(e1, g)
            for g in w2:
                e2 = mat_mul(e2, g)
            assert heis.codec.decode(heis.evaluate_word(w1)) == e1
            assert heis.word_problem(heis.evaluate_word(w1),
                                     heis.evaluate_word(w2)) == (e1 == e2)

    @staticmethod
    def _pair_report(group, pair):
        sub = cayley_automatic_group(
            list(pair), group.raw.relation('U'), None,
            {g: group.raw.relation(f'E_{g}') for g in pair}, padding=PAD,
            inverses={pair[0]: pair[1], pair[1]: pair[0]},
            identity=group.identity)
        return sub.check_group_axioms()

    @pytest.mark.parametrize('pair', ['xX', 'yY', 'zZ'])
    def test_axioms(self, heis, pair):
        """The axioms, decided one generator pair at a time. Measured in the
        sandbox: about 40 s per pair. The engine keeps about 2.5 GB per pair
        after the check, so the three pairs in one process take about 120 s
        and 6 GB at peak, as much as the full `check_group_axioms()` (about
        110 s, 5.9 GB). Under xdist each pair runs in its own worker and
        needs about 2.5 GB. Slow tier."""
        report = self._pair_report(heis, pair)
        assert all(report.values()), [k for k, v in report.items() if not v]

    def test_fo_facts(self, heis):
        assert not heis.is_abelian()
        assert not heis.commute('x', 'y')
        assert heis.commute('x', 'z') and heis.commute('y', 'z')
        for g in 'xyz':
            for n in range(1, 4):
                assert not heis.order_divides(g, n)
        assert heis.word_is_identity(list('xX'))
        # x y X Y = z by the matrix law (computed above in mat_mul)
        assert mat_mul(mat_mul(mat_mul(mat_mul((0, 0, 0), 'x'), 'y'), 'X'),
                       'Y') == (0, 0, 1)
        assert not heis.word_is_identity(list('xyXY'))
        assert heis.word_is_identity(list('xyXYZ'))
        assert not heis.word_is_identity(list('xyXYz'))

    def test_wrong_corner_update_fails_the_axioms(self):
        """``y`` without the corner update ``c += a`` (``Y`` still correct)
        fails ``check_group_axioms()``, and only the y/Y converse check."""
        bad = heisenberg_group(_spec_override={'y': [(1, 1)]})
        report = self._pair_report(bad, 'yY')
        assert [k for k, v in report.items() if not v] == [
            'E_y is the converse of E_Y']

    def test_dropping_the_corner_update_for_both_is_not_an_axiom_error(self):
        """Dropping it for ``y`` and ``Y`` gives the Cayley graph of ℤ³, which
        satisfies every axiom; only the comparison with the matrix law (and
        the commutation of ``x`` and ``y``) notices."""
        z3 = heisenberg_group(_spec_override={'y': [(1, 1)], 'Y': [(1, -1)]})
        report = self._pair_report(z3, 'yY')
        assert all(report.values())
        assert z3.codec.decode(z3.multiply(z3.codec.encode((1, 0, 0)), 'y')) \
            != mat_mul((1, 0, 0), 'y')
        assert z3.commute('x', 'y')


# ---------------------------------------------------------------------------
# the generic factory: quotients and broken automata
# ---------------------------------------------------------------------------

def z2_group():
    """ℤ₂ = ⟨a⟩ on the language a*, with u ≡ v iff |u| ≡ |v| (mod 2): a
    non-injective presentation, so the quotient interpretation is used."""
    alphabet = {'a', PAD}
    language = partial_dfa(alphabet, 1, {'s': {('a',): 's'}}, 's', {'s'})
    # equality: the common prefix of a's, then a tail of even length
    equality = partial_dfa(alphabet, 2, {
        'both': {('a', 'a'): 'both', ('a', PAD): 'odd', (PAD, 'a'): 'odd'},
        'odd': {('a', PAD): 'even', (PAD, 'a'): 'even'},
        'even': {('a', PAD): 'odd', (PAD, 'a'): 'odd'}},
        'both', {'both', 'even'})
    # multiplier: |v| = |u| + 1 (mod 2)
    mult = partial_dfa(alphabet, 2, {
        'both': {('a', 'a'): 'both', ('a', PAD): 'odd', (PAD, 'a'): 'odd'},
        'odd': {('a', PAD): 'even', (PAD, 'a'): 'even'},
        'even': {('a', PAD): 'odd', (PAD, 'a'): 'odd'}},
        'both', {'odd'})
    return cayley_automatic_group(['a'], language, equality, {'a': mult},
                                  inverses={'a': 'a'}, identity=[])


class TestGenericFactory:
    def test_quotient_has_two_elements(self):
        g = z2_group()
        assert g.axioms_hold()
        assert g.check('exists x y.(not Eq(x,y))')
        assert not g.check('exists x y z.((not Eq(x,y)) & (not Eq(y,z)) '
                           '& (not Eq(x,z)))')
        assert g.order_divides('a', 2) and not g.order_divides('a', 1)
        assert g.is_abelian()

    def test_word_problem_and_representatives(self):
        g = z2_group()
        assert g.word_problem(['a'] * 4, [])
        assert g.word_problem(['a'] * 3, ['a'])
        assert not g.word_problem(['a'] * 2, ['a'])
        # one shortlex-least word per class in the quotient
        universe = g.presentation.automata['U']
        assert universe.accepts([]) and universe.accepts(['a'])
        assert not universe.accepts(['a', 'a'])

    def test_validation(self):
        alphabet = {'a', PAD}
        language = partial_dfa(alphabet, 1, {'s': {('a',): 's'}}, 's', {'s'})
        with pytest.raises(ValueError, match='no multiplier'):
            cayley_automatic_group(['a'], language, None, {})
        with pytest.raises(ValueError, match='identifiers'):
            cayley_automatic_group(['a-1'], language, None, {'a-1': None})
        with pytest.raises(ValueError, match='padding'):
            cayley_automatic_group(['a'], language, None, {'a': None},
                                   padding='#')


class TestBrokenAutomataAreDetected:
    @staticmethod
    def rebuild(F, multipliers, inverses):
        return cayley_automatic_group(
            F.generators, F.raw.automata['U'], None, multipliers,
            padding=PAD, inverses=inverses, identity=[])

    def test_wrong_inverse_declaration(self, F2_):
        mult = {x: F2_.raw.automata[f'E_{x}'] for x in F2_.generators}
        broken = self.rebuild(F2_, mult, {**INV, 'a': 'B'})
        report = broken.check_group_axioms()
        assert not all(report.values())
        assert not report['E_B is the converse of E_a']

    def test_swapped_multiplier(self, F2_):
        mult = {x: F2_.raw.automata[f'E_{x}'] for x in F2_.generators}
        mult['a'] = mult['b']                           # a acts like b
        assert not self.rebuild(F2_, mult, INV).axioms_hold()

    def test_missing_edge(self, F2_):
        mult = {x: F2_.raw.automata[f'E_{x}'] for x in F2_.generators}
        alphabet = set(F2_.raw.automata['U'].base_alphabet)
        edge = partial_dfa(alphabet, 2, {'s': {(PAD, 'a'): 'f'}, 'f': {(PAD, PAD): 'f'}},
                           's', {'f'})                  # the edge ε → a
        mult['a'] = mult['a'].intersection(edge.complement())
        report = self.rebuild(F2_, mult, INV).check_group_axioms()
        assert not report['E_a is total']
        assert not report['E_a is onto']
        assert report['E_b is total']

    def test_wrong_equality(self, F2_):
        # identifying every word with the empty one is not compatible with E_a
        alphabet = set(F2_.raw.automata['U'].base_alphabet)
        U = F2_.raw.automata['U']
        mult = {x: F2_.raw.automata[f'E_{x}'] for x in F2_.generators}
        # merge only ε and a, in both directions: Eq stays an equivalence,
        # but neither side of the multipliers respects it
        merge = partial_dfa(alphabet, 2, {
            's': {('a', PAD): 'f', (PAD, 'a'): 'f'}, 'f': {}}, 's', {'f'})
        equality = F2_.raw.automata['Eq'].union(merge)
        broken = cayley_automatic_group(F2_.generators, U, equality, mult,
                                        inverses=INV, identity=[])
        report = broken.check_group_axioms()
        assert report['Eq is reflexive'] and report['Eq is symmetric']
        assert report['Eq is transitive']
        assert not report['E_a respects Eq on its source']
        assert not report['E_a respects Eq on its target']
        assert not broken.axioms_hold()


@pytest.fixture(scope='module')
def F2_():
    return free_group(2)


# -- review follow-ups ----------------------------------------------------
def trivial_group(generators=()):
    """The trivial group on the language {ε}."""
    alphabet = {'a', PAD}
    language = partial_dfa(alphabet, 1, {'s': {}}, 's', {'s'})
    loop = partial_dfa(alphabet, 2, {'s': {}}, 's', {'s'})
    return cayley_automatic_group(list(generators), language, None,
                                  {x: loop for x in generators}, identity=[])


def test_trivial_group_without_generators():
    g = trivial_group()
    assert g.axioms_hold()
    g.graph()                                   # builds the empty Edge
    assert g.check('exists x.(all y.(Eq(x,y)))')       # one element
    assert not g.presentation.check('exists x y.(Edge(x,y))')


def test_empty_language_fails_the_axioms():
    alphabet = {'a', PAD}
    empty = partial_dfa(alphabet, 1, {'s': {}}, 's', set())
    loop = partial_dfa(alphabet, 2, {'s': {}}, 's', {'s'})
    g = cayley_automatic_group(['a'], empty, None, {'a': loop},
                               inverses={'a': 'a'})
    report = g.check_group_axioms()
    assert not report['R is non-empty']
    assert not g.axioms_hold()


def test_padding_and_unknown_letters_are_not_words(F2_):
    assert not F2_.in_language([PAD])
    assert not F2_.in_language(['x'])
    assert not F2_.word_problem([PAD], [])
    assert F2_.word_problem([], [])
    with pytest.raises(ValueError):
        F2_.multiply([PAD], 'a')


def test_multiply_returns_the_shortest_representative():
    g = z2_group()
    assert g.multiply(list('aaaa'), 'a') == ['a']
    assert g.multiply(list('aaa'), 'a') == []


def test_word_is_identity_on_long_words():
    g = z2_group()
    assert g.order_divides('a', 2)
    assert g.order_divides('a', 40)
    assert not g.order_divides('a', 41)


def test_factory_rejects_wrong_tape_counts_and_reserved_padding(F2_):
    U = F2_.raw.automata['U']
    mult = {x: F2_.raw.automata[f'E_{x}'] for x in F2_.generators}
    with pytest.raises(ValueError, match='tape'):
        cayley_automatic_group(F2_.generators, U, None,
                               {**mult, 'a': U}, inverses=INV)
    alphabet = {-2, -1}
    lang = partial_dfa(alphabet, 1, {'s': {}}, 's', {'s'})
    with pytest.raises(ValueError, match='reserved'):
        cayley_automatic_group([], lang, None, {}, padding=-1)


def test_free_abelian_rank_cap():
    with pytest.raises(ValueError):
        free_abelian_group(6)
