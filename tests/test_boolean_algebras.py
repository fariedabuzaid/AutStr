"""FC(N)^k against the reference model `FCSet` (pointwise on a window plus
tails) and against first-order facts about Boolean algebras."""
import itertools as it

import pytest

from autstr.boolean_algebras import FCSet, FiniteCofiniteAlgebra


def elements(window):
    """Every FCSet whose exceptions lie in range(window)."""
    for c in (False, True):
        for r in range(window + 1):
            for ex in it.combinations(range(window), r):
                yield FCSet(ex, c)


@pytest.fixture(scope='module')
def A1():
    return FiniteCofiniteAlgebra(1)


@pytest.fixture(scope='module')
def A2():
    return FiniteCofiniteAlgebra(2)


def relation(P, build):
    S = P.symbolic()
    x, y, z = S.vars('x y z')
    return build(x, y, z).evaluate()


def test_fcset_model_is_a_boolean_algebra():
    """The reference itself: pointwise on a window, tails beyond it."""
    for a, b in it.product(elements(3), repeat=2):
        for n in range(8):
            assert ((a & b).__contains__(n)) == (n in a and n in b)
            assert ((a | b).__contains__(n)) == (n in a or n in b)
            assert ((a ^ b).__contains__(n)) == ((n in a) != (n in b))
            assert ((a - b).__contains__(n)) == (n in a and n not in b)
            assert ((~a).__contains__(n)) == (n not in a)
        assert (a <= b) == (all((n in b) for n in range(8) if n in a)
                            and a.cofinite <= b.cofinite)


def test_codec_round_trip(A1, A2):
    for a in elements(4):
        assert A1.decode(A1.encode(a)) == a
    pool = list(elements(2))
    for a, b in it.product(pool, repeat=2):
        assert A2.decode(A2.encode((a, b))) == (a, b)
    assert A1.encode(FCSet()) == ['0']
    assert A1.encode(FCSet((), True)) == ['1']
    assert A1.encode(FCSet({0, 2})) == ['0', '1', '0', '1']
    assert A1.encode(FCSet({1}, True)) == ['1', '1', '0']


def test_operations_k1_against_model(A1):
    pool = list(elements(2))                       # 12 elements
    ops = {
        'union': (lambda x, y, z: (x + y).eq(z), lambda a, b: a | b),
        'inter': (lambda x, y, z: (x * y).eq(z), lambda a, b: a & b),
        'diff': (lambda x, y, z: (x - y).eq(z), lambda a, b: a - b),
        'xor': (lambda x, y, z: (x @ y).eq(z), lambda a, b: a ^ b),
    }
    for build, model in ops.values():
        rel = relation(A1, build)
        for a, b in it.product(pool, repeat=2):
            true = model(a, b)
            assert rel.contains(a, b, true)
        # and nothing wrong is accepted
        for a, b, c in it.product(pool[:6], repeat=3):
            assert rel.contains(a, b, c) == (model(a, b) == c)
    sub = relation(A1, lambda x, y, z: x.subset(y))
    comp = relation(A1, lambda x, y, z: x.compl_of(y))
    eq = relation(A1, lambda x, y, z: x.eq(y))
    for a, b in it.product(elements(3), repeat=2):
        assert sub.contains(a, b) == (a <= b)
        assert comp.contains(a, b) == (b == ~a)
        assert eq.contains(a, b) == (a == b)


def test_operations_k2_against_model(A2):
    pool = [(a, b) for a, b in it.product(list(elements(1)), repeat=2)][:9]
    pool += [(FCSet({1}), FCSet({0, 2}, True)), (FCSet((), True), FCSet())]

    def comp(f):
        return lambda p, q: tuple(f(u, v) for u, v in zip(p, q))
    for build, model in [
            (lambda x, y, z: (x + y).eq(z), comp(lambda u, v: u | v)),
            (lambda x, y, z: (x * y).eq(z), comp(lambda u, v: u & v)),
            (lambda x, y, z: (x - y).eq(z), comp(lambda u, v: u - v)),
            (lambda x, y, z: (x @ y).eq(z), comp(lambda u, v: u ^ v))]:
        rel = relation(A2, build)
        for p, q in it.product(pool, repeat=2):
            assert rel.contains(p, q, model(p, q))
            assert not rel.contains(p, q, tuple(~u for u in model(p, q)))
    sub = relation(A2, lambda x, y, z: x.subset(y))
    for p, q in it.product(pool, repeat=2):
        assert sub.contains(p, q) == all(u <= v for u, v in zip(p, q))


def test_constants_and_atoms(A1, A2):
    for A, zero, one, atom, nonatom in [
            (A1, FCSet(), FCSet((), True), FCSet({3}), FCSet({1, 2})),
            (A2, (FCSet(), FCSet()), (FCSet((), True),) * 2,
             (FCSet(), FCSet({2})), (FCSet({1}), FCSet({2})))]:
        S = A.symbolic()
        (x,) = S.vars('x')
        assert x.is_zero().contains(zero) and not x.is_zero().contains(one)
        assert x.is_one().contains(one) and not x.is_one().contains(zero)
        assert x.atom().contains(atom)
        assert not x.atom().contains(nonatom)
        assert not x.atom().contains(zero) and not x.atom().contains(one)


def laws(A, three_variables=True):
    """Boolean algebra axioms, as universally quantified FO sentences."""
    S = A.symbolic()
    x, y, z, c = S.vars('x y z c')
    two = [
        ((x + y).eq(y + x)).all([x, y]),
        ((x * y).eq(y * x)).all([x, y]),
        ((x + (x * y)).eq(x)).all([x, y]),
        ((x * (x + y)).eq(x)).all([x, y]),
        (x.compl_of(c).implies((x + c).is_one() & (x * c).is_zero())).all([x, c]),
        (x.subset(y).iff((x + y).eq(y))).all([x, y]),
        (x.eq(y).iff(x.subset(y) & y.subset(x))).all([x, y]),
    ]
    # three variables are affordable on one factor only: the explicit automata
    # of the square have 27 domain states per tape
    three = [
        ((x + (y + z)).eq((x + y) + z)).all([x, y, z]),
        ((x * (y * z)).eq((x * y) * z)).all([x, y, z]),
        ((x * (y + z)).eq((x * y) + (x * z))).all([x, y, z]),
    ]
    return two + (three if three_variables else [])


@pytest.mark.parametrize('fixture', ['A1', 'A2'])
def test_boolean_algebra_axioms(request, fixture):
    for law in laws(request.getfixturevalue(fixture),
                    three_variables=(fixture == 'A1')):
        assert law.check()


@pytest.mark.parametrize('fixture', ['A1', 'A2'])
def test_atomic_with_infinitely_many_atoms(request, fixture):
    A = request.getfixturevalue(fixture)
    S = A.symbolic()
    x, a = S.vars('x a')
    atomic = (~x.is_zero()).implies((a.atom() & a.subset(x)).drop(a)).all(x)
    assert atomic.check()
    assert a.atom().exinf(a).check()
    # a finite Boolean algebra has no infinite set of atoms; here atoms exist
    # below `1` without bound, and cofinite elements have infinitely many
    assert (x.is_one() & (a.atom() & a.subset(x)).exinf(a)).drop(x).check()


def test_finite_elements(A1, A2):
    for A, fin, inf in [
            (A1, FCSet({0, 4}), FCSet({0, 4}, True)),
            (A2, (FCSet({1}), FCSet()), (FCSet({1}), FCSet((), True)))]:
        S = A.symbolic()
        (x,) = S.vars('x')
        assert A.finite(x).contains(fin)
        assert not A.finite(x).contains(inf)


def test_fcset_membership_only_for_naturals():
    assert -1 not in FCSet((), True)
    assert 'a' not in FCSet((), True)
    assert 3 in FCSet((), True)


@pytest.mark.parametrize('bad', [{True}, {0, 'a'}, {-1}, {1.0}])
def test_fcset_rejects_non_naturals(bad):
    with pytest.raises(ValueError):
        FCSet(bad)


@pytest.mark.parametrize('name', ['fin_atom', 'equiv_delta', '_v0', '_v1'])
def test_invariants_do_not_capture_caller_variables(A1, name):
    """The binders inside finite and equivalent must be fresh."""
    S = A1.symbolic()
    v, y = S.var(name), S.var('y' if name != 'y' else 'z')
    fin = A1.finite(v)
    assert fin.variables() == [name]
    assert fin.contains(FCSet({0, 4}))
    assert not fin.contains(FCSet({0, 4}, True))
    eq = A1.equivalent(v, y)
    assert sorted(eq.variables()) == sorted([name, y.variables()[0]])
    rel = eq.evaluate()
    assert rel.contains(FCSet({1}), FCSet({2}))
    assert not rel.contains(FCSet({1}), FCSet({2}, True))


def test_equivalence_classes_are_the_tail_vectors(A1, A2):
    """The reference: x ~ y iff the tail flags agree."""
    for A, pairs in [
            (A1, list(it.product(list(elements(2)), repeat=2))),
            (A2, [((a, b), (c, d)) for a, b, c, d in it.product(
                list(elements(1)), repeat=4)][::7])]:
        S = A.symbolic()
        x, y = S.vars('x y')
        eq = A.equivalent(x, y).evaluate()
        for p, q in pairs:
            tails = (lambda v: (v.cofinite,)) if A.k == 1 else \
                (lambda v: tuple(u.cofinite for u in v))
            assert eq.contains(p, q) == (tails(p) == tails(q))


@pytest.mark.parametrize('n, expected', [(1, True), (2, True), (3, False),
                                         (4, False)])
def test_two_classes_for_k1(A1, n, expected):
    assert A1.has_at_least_classes(n) == expected


def test_four_classes_for_k2(A2):
    """2^2 classes: three pairwise non-equivalent elements exist (the sentence
    for four or five variables is out of reach of the explicit automata; the
    tail-vector test above shows the classes are exactly the 4 tail pairs)."""
    assert A2.has_at_least_classes(3)
    S = A2.symbolic()
    x, y = S.vars('x y')
    eq = A2.equivalent(x, y).evaluate()
    reps = [(FCSet((), c1), FCSet((), c2))
            for c1, c2 in it.product((False, True), repeat=2)]
    for p, q in it.combinations(reps, 2):
        assert not eq.contains(p, q)


def test_powers_are_not_isomorphic(A1):
    """k = 1 has 2 classes, so it differs from k = 2 (4 classes) by a
    first-order sentence."""
    assert A1.has_at_least_classes(2) and not A1.has_at_least_classes(3)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        FiniteCofiniteAlgebra(0)
    with pytest.raises(ValueError):
        FCSet({-1})
    with pytest.raises(ValueError):
        FiniteCofiniteAlgebra(2).encode(FCSet())
