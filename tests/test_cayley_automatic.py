"""Cayley-graph-automatic groups against the group law.

Every factory's automata are compared, by brute force on a window of small
elements, with an independent Python model of the group: free reduction for Fₙ,
vector addition for ℤⁿ, the wreath-product multiplication for ℤₘ≀ℤ and matrix
multiplication for H₃(ℤ). For each element g of the window and generator x the
multiplier must accept (g, g·x) — wherever g·x lies — and reject (g, h) for
every other h of the window.
"""
import itertools as it

import pytest

from autstr.cayley_automatic import (
    PAD, cayley_automatic_group, converse, free_abelian_group, free_group,
    free_reduce, heisenberg_group, lamplighter_encode, lamplighter_group,
    lamplighter_letters, synchronous_dfa,
)
from autstr.utils.automata_tools import pad


def conv(u, v, pad=PAD):
    n = max(len(u), len(v))
    return [(u[i] if i < len(u) else pad, v[i] if i < len(v) else pad)
            for i in range(n)]


def assert_multipliers(group, window, encode, act):
    """E_x accepts exactly the pairs (g, g·x), checked on `window`."""
    pad = group.padding_symbol
    words = {g: list(encode(g)) for g in window}
    for x in group.generators:
        dfa = group.multiplier(x)
        for g in window:
            image = act(g, x)
            assert dfa.accepts(conv(words[g], list(encode(image)), pad)), (g, x)
            for h in window:
                if h != image:
                    assert not dfa.accepts(conv(words[g], words[h], pad)), \
                        (g, x, h)


# ----------------------------------------------------------------------
# Free groups
# ----------------------------------------------------------------------

@pytest.fixture(scope='module')
def f2():
    return free_group(2)


def reduced_words(letters, max_length):
    return [w for n in range(max_length + 1)
            for w in it.product(letters, repeat=n) if free_reduce(w) == w]


def test_free_group_language_is_reduced_words(f2):
    for n in range(5):
        for w in it.product('abAB', repeat=n):
            assert f2.in_language(w) == (free_reduce(w) == w)


def test_free_group_multipliers_follow_free_reduction(f2):
    window = reduced_words('abAB', 3)
    assert_multipliers(f2, window, list,
                       lambda g, x: free_reduce(g + (x,)))


def test_free_group_word_problem(f2):
    for w in it.chain.from_iterable(
            it.product('abAB', repeat=n) for n in range(4)):
        assert f2.represent(w) == free_reduce(w)
    assert f2.equal('abBA', '')
    assert not f2.equal('ab', 'ba')
    assert f2.word_problem('ab', 'ab')
    assert not f2.word_problem('ab', 'ba')
    with pytest.raises(ValueError):
        f2.word_problem('aA', '')


def test_free_group_axioms_and_queries(f2):
    assert all(f2.check_group_axioms().values())
    assert not f2.is_abelian()
    assert f2.satisfies_relator('aA')
    assert f2.satisfies_relator('abBA')
    assert not f2.satisfies_relator('abAB')
    assert not f2.satisfies_relator('aa')         # a has no order 2
    assert f2.commute('a', 'aa')
    assert f2.graph().is_symmetric()
    assert not f2.graph('a').is_symmetric()


def test_free_group_rank_three():
    f3 = free_group(3)
    window = reduced_words('abcABC', 2)
    assert_multipliers(f3, window, list, lambda g, x: free_reduce(g + (x,)))


# ----------------------------------------------------------------------
# Free abelian groups
# ----------------------------------------------------------------------

@pytest.fixture(scope='module')
def z2():
    return free_abelian_group(2)


def add_generator(n):
    def act(g, x):
        k = 'abcdefghijklmnopqrstuvwxyz'.index(x.lower())
        return tuple(v + (1 if x.islower() else -1) * (i == k)
                     for i, v in enumerate(g))
    return act


def test_free_abelian_language_is_normal_forms(z2):
    for n in range(5):
        for w in it.product('abAB', repeat=n):
            assert z2.in_language(w) == (z2.encode(z2.decode(w)) == list(w))


def test_free_abelian_multipliers_add_vectors(z2):
    window = list(it.product(range(-2, 3), repeat=2))
    assert_multipliers(z2, window, z2.encode, add_generator(2))


def test_free_abelian_rank_three():
    z3 = free_abelian_group(3)
    window = list(it.product(range(-1, 2), repeat=3))
    assert_multipliers(z3, window, z3.encode, add_generator(3))
    assert z3.is_abelian()


def test_free_abelian_word_problem_and_axioms(z2):
    act = add_generator(2)
    for w in it.chain.from_iterable(
            it.product('abAB', repeat=n) for n in range(4)):
        g = (0, 0)
        for x in w:
            g = act(g, x)
        assert z2.decode(z2.represent(w)) == g
    assert all(z2.check_group_axioms().values())
    assert z2.is_abelian()
    assert not z2.satisfies_relator('aab')


# ----------------------------------------------------------------------
# Lamplighter groups
# ----------------------------------------------------------------------

def wreath_multiply(g, h, m):
    """(f, p)(f', q) = (f + f'(· - p), p + q) in Z_m wr Z."""
    (f, p), (f2, q) = g, h
    config = dict(f)
    for cell, value in f2:
        config[cell + p] = (config.get(cell + p, 0) + value) % m
    return tuple(sorted((c, v) for c, v in config.items() if v)), p + q


def lamplighter_generators(m):
    return {'t': ((), 1), 'T': ((), -1), 'a': (((0, 1),), 0),
            'A': (((0, m - 1),), 0)}


def lamplighter_window(cells, positions, m):
    configs = [tuple((c, v) for c, v in zip(cells, values) if v)
               for values in it.product(range(m), repeat=len(cells))]
    return [(f, p) for f in configs for p in positions]


@pytest.fixture(scope='module')
def lamplighter():
    return lamplighter_group()


def test_lamplighter_codec_and_language(lamplighter):
    for g in lamplighter_window(range(-2, 2), range(-3, 3), 2):
        word = lamplighter.encode(g)
        assert lamplighter.in_language(word)
        assert lamplighter.decode(word) == g
    letters = lamplighter_letters(2)
    for n in range(3):
        for w in it.product(letters, repeat=n):
            normal = (sum(c[2] != '-' for c in w) == 1
                      and w[-1] != '00-')
            assert lamplighter.in_language(w) == normal, w


@pytest.mark.parametrize('m, cells, positions', [
    (2, range(-2, 2), range(-2, 2)),
    (3, range(-1, 1), range(-2, 2)),
])
def test_lamplighter_multipliers_follow_wreath_product(m, cells, positions):
    group = lamplighter_group(m)
    generators = lamplighter_generators(m)
    assert_multipliers(
        group, lamplighter_window(cells, positions, m), group.encode,
        lambda g, x: wreath_multiply(g, generators[x], m))


def test_lamplighter_word_problem(lamplighter):
    generators = lamplighter_generators(2)
    for w in it.chain.from_iterable(
            it.product('tTa', repeat=n) for n in range(5)):
        g = ((), 0)
        for x in w:
            g = wreath_multiply(g, generators[x], 2)
        assert lamplighter.decode(lamplighter.represent(w)) == g


def test_lamplighter_axioms_and_torsion(lamplighter):
    assert all(lamplighter.check_group_axioms().values())
    assert not lamplighter.is_abelian()
    assert lamplighter.satisfies_relator('aa')        # torsion: a has order 2
    assert not lamplighter.satisfies_relator('tt')
    assert not lamplighter.commute('a', 't')
    assert lamplighter.commute('a', 'taT')           # lamps commute
    assert lamplighter_group(3).satisfies_relator('aaa')


# ----------------------------------------------------------------------
# The Heisenberg group
# ----------------------------------------------------------------------

def heisenberg_multiply(g, h):
    (a, b, c), (x, y, z) = g, h
    return a + x, b + y, c + z + a * y


HEISENBERG = {'x': (1, 0, 0), 'X': (-1, 0, 0), 'y': (0, 1, 0),
              'Y': (0, -1, 0), 'z': (0, 0, 1), 'Z': (0, 0, -1)}


@pytest.fixture(scope='module')
def heisenberg():
    return heisenberg_group()


def test_heisenberg_multipliers_follow_matrix_multiplication(heisenberg):
    window = list(it.product(range(-1, 2), repeat=3))
    act = lambda g, x: heisenberg_multiply(g, HEISENBERG[x])
    assert_multipliers(heisenberg, window, heisenberg.encode, act)
    for g in it.product(range(-3, 4), repeat=3):
        word = heisenberg.encode(g)
        assert heisenberg.in_language(word)
        assert heisenberg.decode(word) == g
        for x in heisenberg.generators:
            assert heisenberg.multiplier(x).accepts(
                conv(word, heisenberg.encode(act(g, x)),
                     heisenberg.padding_symbol))


def test_heisenberg_word_problem(heisenberg):
    for w in it.product('xyXY', repeat=3):
        g = (0, 0, 0)
        for x in w:
            g = heisenberg_multiply(g, HEISENBERG[x])
        assert heisenberg.decode(heisenberg.represent(w)) == g


def test_heisenberg_axioms(heisenberg):
    assert all(heisenberg.check_group_axioms().values())


def test_heisenberg_centre_and_commutator(heisenberg):
    assert not heisenberg.commute('x', 'y')
    assert heisenberg.commute('z', 'y')               # z is central
    assert heisenberg.satisfies_relator('xyXYZ')      # [x, y] = z


# ----------------------------------------------------------------------
# The generic factory: a non-injective coding, and broken data
# ----------------------------------------------------------------------

def padded_unary_z():
    """Z on (a* | A*) e*: the letter e is a no-op, so the coding is onto but
    not injective, and the factory must take the quotient."""
    letters = ['a', 'A', 'e']

    def language_step(state, symbol):
        c = symbol[0]
        if c == 'e':
            return 'tail'
        if state == 'tail' or (state not in (None, c)):
            return None
        return c

    language = synchronous_dfa(letters, 1, None, language_step,
                               lambda s: True)

    def equality_step(state, symbol):
        c, d = symbol
        if state == 'same' and c == d and c in 'aA':
            return 'same'
        if c in ('e', PAD) and d in ('e', PAD):
            return 'tail'
        return None

    equality = synchronous_dfa(letters, 2, 'same', equality_step,
                               lambda s: True)

    def plus_one(state, symbol):
        c, d = symbol
        if state == 'tail':
            return 'tail' if c in ('e', PAD) and d in ('e', PAD) else None
        if c == d and c in 'aA' and state in ('start', c):
            return c
        if state in ('start', 'a') and c in ('e', PAD) and d == 'a':
            return 'tail'
        if state in ('start', 'A') and c == 'A' and d in ('e', PAD):
            return 'tail'
        return None

    multiplier = synchronous_dfa(letters, 2, 'start', plus_one,
                                 lambda s: s == 'tail')
    return language, equality, multiplier


def unary_value(word):
    return sum(1 if c == 'a' else -1 if c == 'A' else 0 for c in word)


@pytest.fixture(scope='module')
def unary():
    language, equality, multiplier = padded_unary_z()
    return cayley_automatic_group(
        ['a', 'A'], language, equality,
        {'a': multiplier, 'A': converse(multiplier)},
        inverses={'a': 'A'}, identity=('e', 'e'))


def test_quotient_by_equality(unary):
    raw = [w for n in range(4) for w in it.product('aAe', repeat=n)
           if unary.in_language(w)]
    for u, v in it.product(raw, raw):
        assert unary.word_problem(u, v) == (unary_value(u) == unary_value(v))
    # one representative per class: the shortest word, a^n or A^n
    universe = unary.presentation.automata['U']
    for w in raw:
        assert universe.accepts(list(w)) == ('e' not in w)
    assert unary.identity == ()
    assert unary.represent('aaAa') == ('a', 'a')
    assert unary.represent('AA') == ('A', 'A')
    assert all(unary.check_group_axioms().values())
    assert unary.is_abelian()


def test_broken_data_is_detected(f2):
    automata = f2.source.automata
    swapped = cayley_automatic_group(
        f2.generators, automata['U'], None,
        {'a': automata['E_b'], 'b': automata['E_a'],
         'A': automata['E_A'], 'B': automata['E_B']},
        inverses=f2.inverses)
    result = swapped.check_group_axioms()
    assert not result['E_A: converse of E_a']
    assert not result['E_B: converse of E_b']
    assert result['E_a: functional']

    # remove the edge 1 --a--> a
    single = pad(synchronous_dfa(['a', 'b', 'A', 'B'], 2, 0,
                                 lambda s, x: 1 if s == 0 and x == (PAD, 'a')
                                 else None, lambda s: s == 1), PAD).minimize()
    missing = automata['E_a'].intersection(single.complement()).minimize()
    broken = cayley_automatic_group(
        f2.generators, automata['U'], None,
        {**{g: automata[f'E_{g}'] for g in f2.generators}, 'a': missing},
        inverses=f2.inverses)
    result = broken.check_group_axioms(['a', 'A'])
    assert not result['E_a: total']
    assert not result['E_a: surjective']
    assert result['E_a: functional']

    # a non-congruence: equality that identifies a with A only
    letters = ['a', 'A', 'e']
    language, equality, multiplier = padded_unary_z()
    coarse = equality.union(synchronous_dfa(
        letters, 2, 0, lambda s, x: 1 if s == 0 and x in (('a', 'A'),
                                                          ('A', 'a'))
        else None, lambda s: s == 1)).minimize()
    bad = cayley_automatic_group(['a', 'A'], language, coarse,
                                 {'a': multiplier, 'A': converse(multiplier)})
    result = bad.check_group_axioms()
    assert not result['Eq: transitive'] or not result['E_a: congruence']


def test_generic_factory_validates_input(f2):
    automata = f2.source.automata
    with pytest.raises(ValueError):
        cayley_automatic_group(['a', 'b'], automata['U'], None,
                               {'a': automata['E_a']})
    with pytest.raises(ValueError):
        cayley_automatic_group(['a'], automata['U'], None,
                               {'a': automata['E_a']}, identity=('a', 'A'))
    with pytest.raises(KeyError):
        f2.multiplier('c')
