"""Automatic linear orders: (Q,<), omega*, zeta.

References: Python string/tuple comparison, exact `Fraction` values of the
binary expansion 0.w, and plain integer comparison.
"""
import itertools
from fractions import Fraction

import pytest

from autstr.orders import OmegaStar, RationalOrder, Zeta

MAXLEN = 5


def words(maxlen):
    return [''.join(t) + '1' for n in range(maxlen)
            for t in itertools.product('01', repeat=n)]


@pytest.fixture(scope="module")
def Q():
    return RationalOrder()


def lex_less(u, v):
    """Python string order: a proper prefix is smaller."""
    return u < v


def test_lt_matches_string_and_fraction_order(Q):
    ws = words(MAXLEN)
    for u, v in itertools.product(ws, ws):
        assert lex_less(u, v) == (RationalOrder.value(u) < RationalOrder.value(v))
    x, y = Q.symbolic().vars('x y')
    lt_rel = x.lt(y).evaluate()
    for u, v in itertools.product(ws, ws):
        assert ((u, v) in lt_rel) == lex_less(u, v), (u, v)


def test_eq_matches(Q):
    x, y = Q.symbolic().vars('x y')
    eq = x.eq(y).evaluate()
    ws = words(4)
    for u, v in itertools.product(ws, ws):
        assert ((u, v) in eq) == (u == v)


def test_domain_is_words_ending_in_one(Q):
    x, = Q.symbolic(Q.default_signature()).vars("x")
    for good in ["1", "011"]:
        assert x.eq(good).check()
    for bad in ["", "0", "10", "110"]:
        with pytest.raises(ValueError):
            Q.encode(bad)


def test_axioms(Q):
    assert Q.is_total_order()
    assert Q.is_dense_without_endpoints()


def test_dense_check_is_not_vacuous():
    # omega* and zeta are total orders but not dense
    assert OmegaStar().is_total_order()
    assert not OmegaStar().check(
        'all x.(all y.(Lt(x,y) -> exists z.(Lt(x,z) & Lt(z,y))))')


def test_codec_roundtrip(Q):
    for w in words(MAXLEN):
        assert Q.decode(Q.encode(w)) == w
    assert Q.encode(Fraction(3, 8)) == ['0', '1', '1']
    assert Q.encode(Fraction(1, 2)) == ['1']
    assert Q.encode(Fraction(1, 4)) == ['0', '1']
    for bad in [Fraction(1, 3), Fraction(3, 2), Fraction(0)]:
        with pytest.raises(ValueError):
            Q.encode(bad)
    with pytest.raises(ValueError):
        Q.encode('10')


def test_fraction_values_are_distinct_and_ordered():
    ws = words(MAXLEN)
    assert sorted(ws) == sorted(ws, key=RationalOrder.value)


def test_omega_star():
    O = OmegaStar()
    x, y = O.symbolic().vars('x y')
    lt = x.lt(y).evaluate()
    for m, n in itertools.product(range(7), repeat=2):
        assert ((m, n) in lt) == (m > n)
    assert O.decode(O.encode(4)) == 4
    # greatest element 0, no least element
    assert O.check('exists x.(all y.(Lt(y,x) | Eq(x,y)))')
    assert not O.check('exists x.(all y.(Lt(x,y) | Eq(x,y)))')


def test_zeta():
    Z = Zeta()
    x, y = Z.symbolic().vars('x y')
    lt = x.lt(y).evaluate()
    for m, n in itertools.product(range(-4, 5), repeat=2):
        assert ((m, n) in lt) == (m < n)
    assert Z.decode(Z.encode(-7)) == -7
    assert Z.is_total_order()
    assert not Z.check('exists x.(all y.(Lt(y,x) | Eq(x,y)))')
    assert not Z.check('exists x.(all y.(Lt(x,y) | Eq(x,y)))')


def test_universal_quantifier_over_longer_witness_tape():
    """Regression: `all y` must strip the padding that projecting a longer y
    leaves on x, or the complement accepts x itself (Z has no greatest
    element, yet used to report one)."""
    Z = Zeta()
    assert not Z.check("exists x.(all y.(not Lt(x,y)))")
    assert Z.check("all x.(exists y.Lt(x,y))")
