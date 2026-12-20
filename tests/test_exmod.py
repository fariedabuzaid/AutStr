"""The modulo-counting quantifier ∃^(r,m) on the word engine.

Reference: for a body whose witness sets are bounded or whose fibres are known
by the structure, the number of witnesses is counted by brute force --
membership of the *body* relation (never of the `exmod` result) for every
candidate element -- and compared with the residue the quantifier reports.
"""
import itertools

import pytest

from autstr.arithmetic import BuechiArithmetic
from autstr.infinite_graphs import IntegerGrid, RegularTree
from autstr.symbolic import SymbolicSymbolError
from autstr.utils.automata_tools import exmod_automaton


@pytest.fixture(scope='module')
def N():
    return BuechiArithmetic().symbolic()


# ----------------------------------------------------------------------
# Presburger arithmetic over the naturals
# ----------------------------------------------------------------------

LIMIT = 14


def test_fibre_size_is_x(N):
    """phi(x, y) = y < x has exactly x witnesses."""
    x, y = N.vars('x y')
    for m in range(1, 6):
        for r in range(m):
            result = x.gt(y).exmod(y, r, m).evaluate()
            assert result.variables == ['x']
            for n in range(LIMIT):
                assert (n in result) == (n % m == r), (n, r, m)


def test_brute_force_counts_two_parameters(N):
    """phi(x, z, y) = (y + z = x): one witness iff z <= x, else none."""
    x, z, y = N.vars('x z y')
    body = (y + z).eq(x)
    brute = body.evaluate()
    assert brute.variables == ['x', 'y', 'z']
    for m in range(1, 5):
        for r in range(m):
            result = body.exmod(y, r, m).evaluate()
            assert result.variables == ['x', 'z']
            for a, b in itertools.product(range(7), repeat=2):
                count = sum(brute.contains(x=a, y=c, z=b) for c in range(12))
                assert result.contains(x=a, z=b) == (count % m == r), \
                    (a, b, r, m)


def test_count_of_even_witnesses(N):
    """y < x and y even: ceil(x / 2) witnesses (the witness is constrained by
    a quantified subformula, so the body automaton is not a plain order)."""
    x, y, w = N.vars('x y w')
    body = x.gt(y) & (w + w).eq(y).drop(w)
    for m in (2, 3, 4):
        for r in range(m):
            result = body.exmod(y, r, m)
            for n in range(LIMIT):
                assert (n in result) == (((n + 1) // 2) % m == r), (n, r, m)


def test_witness_in_the_middle_tape(N):
    """The counted variable is not the last tape: the tape order is by name."""
    a, b, c = N.vars('a b c')
    # b strictly between a and c: c - a - 1 witnesses (a < c)
    body = a.lt(b) & b.lt(c)
    result = body.exmod(b, 1, 3).evaluate()
    assert result.variables == ['a', 'c']
    for u, v in itertools.product(range(8), repeat=2):
        expected = v > u and (v - u - 1) % 3 == 1
        assert result.contains(a=u, c=v) == expected, (u, v)


def test_infinite_fibres_are_never_counted(N):
    """phi(x, y) = x <= y has infinitely many witnesses for every x."""
    x, y = N.vars('x y')
    body = x.lt(y) | x.eq(y)
    for m in range(1, 5):
        for r in range(m):
            assert body.exmod(y, r, m).is_empty()


def test_mixed_finite_and_infinite_fibres(N):
    """(y < x) for even x, (y > x) for odd x: only even x have a finite fibre."""
    x, y, w = N.vars('x y w')
    even = (w + w).eq(x).drop(w)
    body = (even & y.lt(x)) | (~even & y.gt(x))
    finite_even = body.exmod(y, 0, 1).evaluate()
    for n in range(LIMIT):
        assert (n in finite_even) == (n % 2 == 0)
    mod3 = body.exmod(y, 2, 3).evaluate()
    for n in range(LIMIT):
        assert (n in mod3) == (n % 2 == 0 and n % 3 == 2)


def test_unbounded_tail_after_the_parameters_end(N):
    """Witnesses longer than every parameter: y > x with y + y = y + y."""
    x, y = N.vars('x y')
    assert x.lt(y).exmod(y, 0, 2).is_empty()
    assert x.lt(y).exmod(y, 1, 2).is_empty()


def test_sentences(N):
    y, = N.vars('y')
    bounded = y.lt(N.const(5))
    for m in range(1, 8):
        for r in range(m):
            assert bounded.exmod(y, r, m).check() == (5 % m == r), (r, m)
    assert not y.gt(N.const(5)).exmod(y, 0, 1).check()


def test_empty_fibre_counts_zero(N):
    x, y = N.vars('x y')
    body = y.lt(x) & y.gt(x)
    assert body.exmod(y, 0, 3).evaluate().contains(x=4)
    assert not body.exmod(y, 1, 3).evaluate().contains(x=4)


def test_reduces_residue_and_m_equals_one(N):
    x, y = N.vars('x y')
    body = x.gt(y)
    assert (body.exmod(y, 7, 5)).evaluate().contains(x=2)
    assert body.exmod(y, 5, 1).evaluate().contains(x=4)       # finite, any size
    assert body.exmod(y, -1, 3).evaluate().contains(x=2)       # -1 = 2 mod 3


def test_finitely_many_is_sugar_for_two_residues(N):
    """"finite" = exmod(0,2) or exmod(1,2) = exmod(0,1) (Klimmer-Kuske-Pfau,
    proof of Thm 5.1)."""
    x, y = N.vars('x y')
    for body in (x.gt(y), x.lt(y), y.eq(x)):
        finite = body.exmod(y, 0, 1).evaluate()
        sugar = (body.exmod(y, 0, 2) | body.exmod(y, 1, 2)).evaluate()
        for n in range(LIMIT):
            assert (n in finite) == (n in sugar)


def test_composes_with_other_connectives(N):
    x, y = N.vars('x y')
    odd = x.gt(y).exmod(y, 1, 2)
    assert (~odd & x.gt(N.const(2))).contains(x=4)
    assert not (~odd & x.gt(N.const(2))).contains(x=5)
    nested = x.gt(y).exmod(y, 0, 2).exmod(x, 0, 2)    # nothing: infinitely many x
    assert nested.is_empty()


def test_errors(N):
    x, y, z = N.vars('x y z')
    with pytest.raises(SymbolicSymbolError, match="not free"):
        x.lt(y).exmod(z, 0, 2).evaluate()
    with pytest.raises(ValueError):
        x.lt(y).exmod(y, 0, 0)
    with pytest.raises(ValueError):
        x.lt(y).exmod('x y', 0, 2)
    with pytest.raises(ValueError):
        exmod_automaton(N.backend.presentation.relation('Lt'), 5, 0, 2)


# ----------------------------------------------------------------------
# graphs: degrees
# ----------------------------------------------------------------------

def test_grid_degree_four():
    G = IntegerGrid(2).symbolic()
    x, y = G.vars('x y')
    for m, r in ((4, 0), (2, 0), (1, 0)):
        assert x.adj(y).exmod(y, r, m).all('x').check(), (r, m)
    assert not x.adj(y).exmod(y, 1, 2).check()
    assert not x.adj(y).exmod(y, 3, 4).check()


def test_path_degree_two():
    G = IntegerGrid(1).symbolic()
    x, y = G.vars('x y')
    assert x.adj(y).exmod(y, 0, 2).all('x').check()
    assert not x.adj(y).exmod(y, 1, 2).check()


def test_regular_tree_degrees():
    """Root degree 2, every other vertex degree 3, checked against the
    known degrees on all words of length <= 4."""
    tree = RegularTree(2)
    G = tree.symbolic()
    x, y = G.vars('x y')
    for m in range(1, 6):
        for r in range(m):
            result = x.adj(y).exmod(y, r, m).evaluate()
            for length in range(5):
                for word in itertools.product((0, 1), repeat=length):
                    degree = 2 if length == 0 else 3
                    assert result.contains(x=word) == (degree % m == r), \
                        (word, r, m)


def test_regular_tree_descendants_are_infinite():
    """Prefix(x, y): the descendants of a vertex are infinite in number."""
    G = RegularTree(2).symbolic()
    x, y = G.vars('x y')
    prefix = G.atom('Prefix', [x, y])
    for m in range(1, 4):
        for r in range(m):
            assert prefix.exmod(y, r, m).is_empty()
    # ancestors, in contrast: finitely many, depth + 1 of them
    ancestors = G.atom('Prefix', [y, x]).exmod(y, 0, 3).evaluate()
    for length in range(7):
        assert ancestors.contains(x=(0,) * length) == ((length + 1) % 3 == 0)


# ----------------------------------------------------------------------
# a finite graph presented by hand: degree residues against direct counts
# ----------------------------------------------------------------------

def test_finite_graph_degrees():
    from autstr.presentations import AutomaticPresentation
    from autstr.symbolic import graph_signature
    from autstr.utils.automata_tools import partial_dfa

    pad, vertices = '*', 'abcdefg'
    alphabet = set(vertices) | {pad}
    edges = {('a', 'b'), ('a', 'c'), ('a', 'd'), ('a', 'e'), ('b', 'c'),
             ('d', 'e'), ('e', 'f')}                      # g is isolated
    edges |= {(v, u) for u, v in edges}
    universe = partial_dfa(alphabet, 1, {0: {(v,): 1 for v in vertices}, 1: {}},
                           0, {1})
    edge = partial_dfa(alphabet, 2, {0: {e: 1 for e in edges}, 1: {}}, 0, {1})
    presentation = AutomaticPresentation({'U': universe, 'E': edge},
                                         padding_symbol=pad)
    G = presentation.symbolic(graph_signature(['E'], edge='E'))
    x, y = G.vars('x y')
    for m in range(1, 6):
        for r in range(m):
            result = x.adj(y).exmod(y, r, m).evaluate()
            for v in vertices:
                degree = sum((v, u) in edges for u in vertices)
                assert result.contains(x=(v,)) == (degree % m == r), (v, r, m)


def test_class_backend_is_not_supported():
    from autstr.graphs import PathWidthClass
    C = PathWidthClass(2).symbolic()
    x, y = C.vars('x y')
    with pytest.raises(NotImplementedError):
        C.atom('E', [x, y]).exmod(y, 0, 2).evaluate()
