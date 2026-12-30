"""Counting and growth of definable relations (word engine).

References: brute-force enumeration of the tuples (values are enumerated
directly in Python, the norm is the longest binary encoding), brute-force
counts of words of random DFAs, and the Perron-Frobenius criterion of
Krieger, Rampersad, Shallit (arXiv:0711.4990, §3.2 after Lemma 8) on the transition matrix.
"""
import itertools as it
import random

import numpy as np
import pytest

from autstr.arithmetic import BuechiArithmetic
from autstr.presentations import AutomaticPresentation
from autstr.sparse_automata import SparseDFA
from autstr.utils.automata_tools import (
    count_by_length, count_tuples_by_norm, create_sparse_dfa, growth_class,
)
from test_automata_tools import random_dfa, run, words


def regex_dfa(states, transitions, start, final, alphabet):
    """Complete DFA from a dict {state: {letter: state}} over 1-tape letters."""
    return create_sparse_dfa(
        states=set(states), input_symbols={(a,) for a in alphabet},
        transitions={q: {(a,): t for a, t in row.items()}
                     for q, row in transitions.items()},
        initial_state=start, final_states=set(final))


def norm(n: int) -> int:
    return len(BuechiArithmetic.encode(n))


def brute_count(arity, predicate, n_max):
    """Tuples of naturals by the longest binary encoding, enumerated directly."""
    counts = [0] * (n_max + 1)
    for values in it.product(range(2 ** n_max), repeat=arity):
        k = max(norm(v) for v in values)
        if k <= n_max and predicate(*values):
            counts[k] += 1
    return counts


@pytest.fixture(scope='module')
def N():
    return BuechiArithmetic()


# ---------------------------------------------------------------- counts

class TestCountByLength:
    @pytest.mark.parametrize('seed', range(12))
    def test_random_dfas_against_enumeration(self, seed):
        rng = random.Random(seed)
        arity = rng.choice([1, 2])
        m = rng.choice([2, 3])
        dfa = random_dfa(rng, rng.randint(1, 8), m, arity)
        n_max = 5 if m ** arity <= 4 else 4
        expected = [0] * (n_max + 1)
        for w in words(m ** arity, n_max):
            if run(dfa, w):
                expected[len(w)] += 1
        assert count_by_length(dfa, n_max) == expected

    def test_non_power_of_two_alphabet(self):
        # three letters: the bit pattern 11 is not a letter and must not count
        dfa = regex_dfa([0], {0: {'a': 0, 'b': 0, 'c': 0}}, 0, [0], 'abc')
        assert count_by_length(dfa, 4) == [3 ** n for n in range(5)]

    def test_dead_states_are_not_counted_into(self, monkeypatch):
        # Only the empty word is accepted; state 1 is a rejecting sink that
        # would accumulate 2^n paths. The DP must not follow paths into it.
        import autstr.utils.automata_tools as at
        dfa = regex_dfa([0, 1], {0: {'a': 1, 'b': 1}, 1: {'a': 1, 'b': 1}},
                        0, [0], 'ab')
        biggest = [0]

        class Mult(int):
            def __rmul__(self, other):
                biggest[0] = max(biggest[0], int(other) * int(self))
                return int(other) * int(self)

        real = at._transition_counts
        monkeypatch.setattr(at, '_transition_counts', lambda d: [
            {t: Mult(m) for t, m in row.items()} for row in real(d)])
        assert at.count_by_length(dfa, 300) == [1] + [0] * 300
        assert biggest[0] < 2 ** 8

    def test_big_integers(self):
        dfa = regex_dfa([0], {0: {'a': 0, 'b': 0}}, 0, [0], 'ab')
        assert count_by_length(dfa, 200)[200] == 2 ** 200

    def test_n_max_zero_and_negative(self):
        dfa = regex_dfa([0, 1], {0: {'a': 1}, 1: {'a': 1}}, 0, [0], 'a')
        assert count_by_length(dfa, 0) == [1]
        with pytest.raises(ValueError):
            count_by_length(dfa, -1)

    def test_empty_language(self):
        dfa = regex_dfa([0], {0: {'a': 0}}, 0, [], 'a')
        assert count_by_length(dfa, 3) == [0, 0, 0, 0]
        assert growth_class(dfa) == 'finite'


# ---------------------------------------------------------------- growth

class TestGrowthClass:
    def test_astar_bstar(self):
        dfa = regex_dfa([0, 1, 2], {0: {'a': 0, 'b': 1}, 1: {'a': 2, 'b': 1},
                                    2: {'a': 2, 'b': 2}}, 0, [0, 1], 'ab')
        assert growth_class(dfa) == ('polynomial', 1)
        assert count_by_length(dfa, 4) == [1, 2, 3, 4, 5]

    def test_all_words_exponential(self):
        dfa = regex_dfa([0], {0: {'a': 0, 'b': 0}}, 0, [0], 'ab')
        assert growth_class(dfa) == 'exponential'

    def test_finite(self):
        dfa = regex_dfa([0, 1, 2], {0: {'a': 1, 'b': 2}, 1: {'a': 2, 'b': 2},
                                    2: {'a': 2, 'b': 2}}, 0, [0, 1], 'ab')
        assert growth_class(dfa) == 'finite'

    def test_single_cycle_is_polynomial_degree_zero(self):
        dfa = regex_dfa([0], {0: {'a': 0}}, 0, [0], 'a')
        assert growth_class(dfa) == ('polynomial', 0)

    def test_degree_two_chain(self):
        # a* b* c*: three cycles in sequence
        t = {0: {'a': 0, 'b': 1, 'c': 2}, 1: {'a': 3, 'b': 1, 'c': 2},
             2: {'a': 3, 'b': 3, 'c': 2}, 3: {'a': 3, 'b': 3, 'c': 3}}
        dfa = regex_dfa(range(4), t, 0, [0, 1, 2], 'abc')
        assert growth_class(dfa) == ('polynomial', 2)

    def test_dead_exponential_part_is_trimmed(self):
        # the (a|b)* component is not co-reachable, so it must not count
        t = {0: {'a': 0, 'b': 1}, 1: {'a': 1, 'b': 1}}
        dfa = regex_dfa([0, 1], t, 0, [0], 'ab')
        assert growth_class(dfa) == ('polynomial', 0)

    def test_two_cycles_through_one_state_is_exponential(self):
        # (ab|ac)*: state 0 has two cycles through it, one SCC of size 2
        t = {0: {'a': 1, 'b': 3, 'c': 3}, 1: {'a': 3, 'b': 0, 'c': 0},
             3: {'a': 3, 'b': 3, 'c': 3}}
        dfa = regex_dfa([0, 1, 3], t, 0, [0], 'abc')
        assert growth_class(dfa) == 'exponential'

    @pytest.mark.parametrize('seed', range(25))
    def test_against_perron_frobenius_and_counts(self, seed):
        rng = random.Random(100 + seed)
        dfa = random_dfa(rng, rng.randint(1, 7), 2, rng.choice([1, 2]))
        cls = growth_class(dfa)
        counts = count_by_length(dfa, 60)
        # trimmed transition matrix
        table = dfa.dense_next()
        n = dfa.num_states
        reach = {dfa.start_state}
        todo = [dfa.start_state]
        while todo:
            q = todo.pop()
            for t in set(table[q].tolist()) - reach:
                reach.add(t)
                todo.append(t)
        co = {q for q in reach if dfa.is_accepting[q]}
        grew = True
        while grew:
            grew = False
            for q in reach - co:
                if set(table[q].tolist()) & co:
                    co.add(q)
                    grew = True
        useful = sorted(co)
        if not useful:
            assert cls == 'finite'
            assert not any(counts)
            return
        A = np.zeros((len(useful), len(useful)))
        for i, p in enumerate(useful):
            for t in table[p]:
                if t in co:
                    A[i, useful.index(t)] += 1
        rho = max(abs(np.linalg.eigvals(A)))
        if rho < 1e-9:
            assert cls == 'finite'
        elif rho < 1 + 1e-9:
            assert isinstance(cls, tuple) and cls[0] == 'polynomial'
        else:
            assert cls == 'exponential'
        # the counts agree with the class
        if cls == 'finite':
            assert counts[-1] == 0
        elif cls == 'exponential':
            assert counts[60] > 60 ** 3 or counts[60] >= counts[30] * 2
        else:
            d = cls[1]
            assert counts[60] <= 61 ** (d + 1) * 60
            # the degree: the cumulative count is Theta(n^(d+1)), so
            # S(2n)/S(n) -> 2^(d+1) (the counts themselves may vanish on
            # residue classes, which is why the cumulative count is used)
            long = count_by_length(dfa, 400)
            S = np.cumsum([float(c) for c in long])
            assert S[60] > 0
            slope = np.log2(S[400] / S[200])
            assert abs(slope - (d + 1)) < 0.25, (slope, d)


def _slope(dfa, n=400):
    S = np.cumsum([float(c) for c in count_by_length(dfa, n)])
    return np.log2(S[n] / S[n // 2])


def _cycle_dag(rng):
    """A random DFA with a DAG of simple cycles (periods 1-3) of letter a/b/c
    on trimmed states, plus a dead sink. Returns (dfa, expected degree)."""
    k = rng.randint(1, 4)
    # component i: a cycle of length p_i; edges only to later components,
    # leaving the cycle on a letter of its own
    periods = [rng.randint(1, 3) for _ in range(k)]
    base, s = [], 0
    for p in periods:
        base.append(s)
        s += p
    sink = s
    letters = 'abcdefgh'
    trans = {q: {} for q in range(sink + 1)}
    for l in letters:
        trans[sink][l] = sink
    # exits[i] = set of later components reachable by a single exit letter
    exits = {i: [j for j in range(i + 1, k) if rng.random() < 0.5]
             for i in range(k)}
    for i, p in enumerate(periods):
        for j in range(p):
            q = base[i] + j
            trans[q]['a'] = base[i] + (j + 1) % p
            for e, t in enumerate(exits[i]):
                trans[q][letters[1 + e]] = base[t]
            for l in letters:
                trans[q].setdefault(l, sink)
    final = set()
    for i, p in enumerate(periods):
        final.update(base[i] + j for j in range(p) if rng.random() < 0.7)
    final.add(base[0])  # the start component is reachable and useful
    dfa = regex_dfa(range(sink + 1), trans, 0, final, letters)
    # longest chain of components 0 -> ... that can reach a final state:
    # computed on the component DAG (cycles with a final state count)
    has_final = [any(base[i] + j in final for j in range(p))
                 for i, p in enumerate(periods)]
    reaches = [None] * k   # max number of final-bearing cycles on a path from i
    for i in reversed(range(k)):
        best = max([reaches[t] for t in exits[i]], default=0)
        if best == 0 and not has_final[i]:
            reaches[i] = 0
        else:
            reaches[i] = best + 1
    # a cycle without final state still lies on a path to a final one and is
    # counted; one on a path with no final state is dead (0)
    return dfa, reaches[0] - 1


class TestPolynomialDegrees:
    def test_parallel_branches_take_the_maximum(self):
        # a+ | b+ : two parallel cycles, degree 0
        t = {0: {'a': 1, 'b': 2}, 1: {'a': 1, 'b': 3}, 2: {'a': 3, 'b': 2},
             3: {'a': 3, 'b': 3}}
        dfa = regex_dfa(range(4), t, 0, [1, 2], 'ab')
        assert growth_class(dfa) == ('polynomial', 0)
        assert count_by_length(dfa, 4) == [0, 2, 2, 2, 2]

    @pytest.mark.parametrize('seed', range(40))
    def test_random_cycle_dags(self, seed):
        dfa, d = _cycle_dag(random.Random(seed))
        cls = growth_class(dfa)
        assert cls == ('polynomial', d)
        assert abs(_slope(dfa) - (d + 1)) < 0.3

    def test_cycle_dags_cover_positive_degrees(self):
        degrees = {_cycle_dag(random.Random(s))[1] for s in range(40)}
        assert {0, 1, 2} <= degrees

    def test_krieger_rampersad_shallit_form(self):
        # x1 y1* x2 y2* x3 with k = 2 cycles on the path: order Theta(m^(k-1))
        # (arXiv:0711.4990, Sect. 3.1), i.e. our ('polynomial', k - 1) = 1.
        # Words a b^i c d^j e of length m: i + j = m - 3, so m - 2 of them.
        t = {0: {'a': 1, 'b': 5, 'c': 5, 'd': 5, 'e': 5},
             1: {'a': 5, 'b': 1, 'c': 2, 'd': 5, 'e': 5},
             2: {'a': 5, 'b': 5, 'c': 5, 'd': 2, 'e': 3},
             3: {s: 5 for s in 'abcde'}, 5: {s: 5 for s in 'abcde'}}
        t[4] = {s: 5 for s in 'abcde'}
        dfa = regex_dfa([0, 1, 2, 3, 4, 5], t, 0, [3], 'abcde')
        assert growth_class(dfa) == ('polynomial', 1)
        assert count_by_length(dfa, 8) == [0, 0, 0, 1, 2, 3, 4, 5, 6]

    def test_periodic_language_even_length(self):
        # (aa)*: count 1,0,1,0,... ; degree 0
        dfa = regex_dfa([0, 1], {0: {'a': 1}, 1: {'a': 0}}, 0, [0], 'a')
        assert growth_class(dfa) == ('polynomial', 0)
        assert count_by_length(dfa, 6) == [1, 0, 1, 0, 1, 0, 1]
        assert abs(_slope(dfa) - 1) < 0.05

    def test_periodic_language_odd_count_vanishes(self):
        # (aa)*a: the count is 0 at every even n
        dfa = regex_dfa([0, 1], {0: {'a': 1}, 1: {'a': 0}}, 0, [1], 'a')
        assert growth_class(dfa) == ('polynomial', 0)
        assert count_by_length(dfa, 60)[60] == 0
        assert abs(_slope(dfa) - 1) < 0.05

    def test_mixed_period_blocks_not_aperiodic(self):
        # x(bb)*y(ccc)*: cycles of length 2 and 3, yet the count is eventually
        # positive and Theta(m): periodicity is not what limits the Theta claim.
        t = {0: {'x': 1}, 1: {'b': 2, 'y': 3}, 2: {'b': 1},
             3: {'c': 4}, 4: {'c': 5}, 5: {'c': 3}}
        dfa = regex_dfa(range(7), {q: {**{s: 6 for s in 'xbyc'}, **r}
                                   for q, r in {**t, 6: {}}.items()},
                        0, [3], 'xbyc')
        assert growth_class(dfa) == ('polynomial', 1)
        assert count_by_length(dfa, 20) == [
            0, 0, 1, 0, 1, 1, 1, 1, 2, 1, 2, 2, 2, 2, 3, 2, 3, 3, 3, 3, 4]

    def test_periodic_two_blocks(self):
        # (aa)*(bb)*: degree 1, count (n/2 + 1) for even n, 0 for odd n
        t = {0: {'a': 1, 'b': 2}, 1: {'a': 0, 'b': 4}, 2: {'a': 4, 'b': 3},
             3: {'a': 4, 'b': 2}, 4: {'a': 4, 'b': 4}}
        dfa = regex_dfa(range(5), t, 0, [0, 3], 'ab')
        assert growth_class(dfa) == ('polynomial', 1)
        assert count_by_length(dfa, 6) == [1, 0, 2, 0, 3, 0, 4]
        assert abs(_slope(dfa) - 2) < 0.1


# ---------------------------------------------------- presentation level

class TestPresentationCounts:
    def test_addition_relation(self, N):
        assert N.count('A(x,y,z)', 5) == brute_count(
            3, lambda x, y, z: x + y == z, 5)

    def test_order_relation(self, N):
        assert N.count('Lt(x,y)', 6) == brute_count(2, lambda x, y: x < y, 6)

    def test_universe_and_single_variable(self, N):
        # elements: 0 and each n >= 1; one natural per value, norm = bit length
        assert N.count('Eq(x,x)', 6) == brute_count(1, lambda x: True, 6)

    def test_formula_with_quantifier(self, N):
        # x is even: exists y. x = y + y
        assert N.count('exists y. A(y,y,x)', 6) == brute_count(
            1, lambda x: x % 2 == 0, 6)

    def test_tuple_variable_order_is_irrelevant_to_counts(self, N):
        assert N.count('Lt(y,x)', 5) == N.count('Lt(x,y)', 5)

    def test_no_malformed_words_are_accepted(self, N):
        """The counting argument needs well-formed convolutions only."""
        dfa = N.evaluate('A(x,y,z)')
        pad = '*'
        letters = sorted(dfa.base_alphabet)
        for length in range(1, 4):
            for w in it.product(it.product(letters, repeat=3), repeat=length):
                if not dfa.accepts([tuple(s) for s in w]):
                    continue
                for tape in range(3):
                    col = [s[tape] for s in w]
                    seen_pad = False
                    for c in col:
                        if c == pad:
                            seen_pad = True
                        else:
                            assert not seen_pad, w

    @pytest.mark.parametrize('formula, arity, pred', [
        ('Eq(x,x) | Eq(y,y)', 2, lambda x, y: True),
        ('Lt(x,y) | Eq(z,z)', 3, lambda x, y, z: True),
        ('Lt(x,y) | Lt(z,z)', 3, lambda x, y, z: x < y),
        ('Lt(x,y) | Lt(y,x)', 2, lambda x, y: x != y),
        ('A(x,y,z) | Lt(x,y)', 3, lambda x, y, z: x + y == z or x < y),
    ])
    def test_disjunctions_count_only_well_formed_tuples(self, N, formula,
                                                        arity, pred):
        """Operands of a disjunction are expanded without a domain
        restriction; the raw automaton accepts empty components and padding
        inside a tape."""
        assert N.count(formula, 3) == brute_count(arity, pred, 3)

    def test_disjunction_with_free_variable_is_not_finite(self, N):
        # a finite relation or a variable that never occurs in it
        assert N.growth('A(x,x,x) | Eq(y,y)') == 'exponential'
        assert N.growth('Eq(x,x) | Eq(y,y)') == N.growth('Eq(x,x) & Eq(y,y)')

    def test_n_max_must_be_a_non_negative_int(self, N):
        for bad in (True, 1.5, '2', None):
            with pytest.raises(ValueError):
                N.count('Lt(x,y)', bad)
        x, y = N.symbolic().vars('x y')
        with pytest.raises(ValueError):
            x.lt(y).count(True)
        with pytest.raises(ValueError):
            count_by_length(N.evaluate('Lt(x,y)'), True)
        # sentences too
        with pytest.raises(ValueError):
            N.count('exists x. Eq(x,x)', True)

    def test_sentences(self, N):
        assert N.count('exists x. Lt(x,x)', 3) == [0, 0, 0, 0]
        assert N.count('exists x. Eq(x,x)', 3) == [1, 0, 0, 0]
        assert N.growth('exists x. Eq(x,x)') == 'finite'

    def test_empty_relation(self, N):
        assert N.count('Lt(x,y) & Lt(y,x)', 4) == [0] * 5
        assert N.growth('Lt(x,y) & Lt(y,x)') == 'finite'

    def test_n_max_zero(self, N):
        # no natural has a norm-0 encoding: the empty word is not a natural
        assert N.count('Lt(x,y)', 0) == [0]
        with pytest.raises(ValueError):
            N.count('Lt(x,y)', -1)

    def test_growth_of_arithmetic_is_exponential(self, N):
        assert N.growth('Lt(x,y)') == 'exponential'
        assert N.growth('A(x,y,z)') == 'exponential'

    def test_finite_relation(self, N):
        # x + x = x only for x = 0, whose encoding "0" has norm 1
        assert N.growth('A(x,x,x)') == 'finite'
        assert N.count('A(x,x,x)', 4) == [0, 1, 0, 0, 0]


def _unary_presentation():
    """The naturals in unary (alphabet {1, *}) with equality E."""
    universe = create_sparse_dfa(
        states={'u', 's'}, input_symbols={('1',), ('*',)},
        transitions={'u': {('1',): 'u', ('*',): 's'},
                     's': {('1',): 's', ('*',): 's'}},
        initial_state='u', final_states={'u'})
    letters = [('1', '1'), ('1', '*'), ('*', '1'), ('*', '*')]
    equal = create_sparse_dfa(
        states={0, 1}, input_symbols=set(letters),
        transitions={0: {l: (0 if l == ('1', '1') else 1) for l in letters},
                     1: {l: 1 for l in letters}},
        initial_state=0, final_states={0})
    return AutomaticPresentation({'U': universe, 'E': equal},
                                 padding_symbol='*')


class TestUnary:
    def test_unary_naturals_are_polynomial_degree_zero(self):
        P = _unary_presentation()
        assert P.growth('E(x,x)') == ('polynomial', 0)
        assert P.count('E(x,x)', 5) == [1] * 6
        assert P.growth('E(x,y)') == ('polynomial', 0)
        assert P.count('E(x,y)', 4) == [1] * 5

    def test_all_pairs_have_linear_growth(self):
        P = _unary_presentation()
        # pairs with max(|x|, |y|) = n number 2n + 1 (n = 0: the empty pair)
        assert P.count('E(x,x) & E(y,y)', 5) == [2 * n + 1 for n in range(6)]
        assert P.growth('E(x,x) & E(y,y)') == ('polynomial', 1)


# ---------------------------------------------------------- symbolic layer

class TestSymbolic:
    def test_formula_and_relation(self, N):
        x, y, z = N.symbolic().vars('x y z')
        f = (x + y).eq(z)
        assert f.count(5) == brute_count(3, lambda a, b, c: a + b == c, 5)
        assert f.evaluate().count(5) == f.count(5)
        assert f.growth() == 'exponential'
        assert x.lt(y).growth() == 'exponential'

    def test_disjunction_counts_and_growth(self, N):
        x, y, z = N.symbolic().vars('x y z')
        assert (x.eq(x) | y.eq(y)).count(3) == brute_count(
            2, lambda a, b: True, 3)
        assert (x.lt(y) | z.eq(z)).count(3) == brute_count(
            3, lambda a, b, c: True, 3)
        assert (x.eq(x) | y.eq(y)).growth() == (x.eq(x) & y.eq(y)).growth()

    def test_formula_count_validates_before_evaluating(self, N, monkeypatch):
        x, y = N.symbolic().vars('x y')
        f = x.lt(y)

        def boom(*a, **k):
            raise AssertionError('evaluated before validating n_max')
        monkeypatch.setattr(type(f), 'evaluate', boom)
        for bad in (True, -1, 1.5):
            with pytest.raises(ValueError):
                f.count(bad)

    def test_matches_enumeration(self, N):
        x, y = N.symbolic().vars('x y')
        f = x.lt(y) & y.lt(6)
        tuples = list(f)
        by_norm = [0] * 4
        for a, b in tuples:
            k = max(norm(a), norm(b))
            if k < 4:
                by_norm[k] += 1
        assert f.count(3) == by_norm
        assert f.growth() == 'finite'


def test_canonical_restriction_is_needed(N):
    """The raw automaton accepts every tuple with any number of all-padding
    columns, so its word counts are not the tuple counts."""
    dfa = N.evaluate('Lt(x,y)')
    assert count_by_length(dfa, 4) != count_tuples_by_norm(dfa, 4, '*')
