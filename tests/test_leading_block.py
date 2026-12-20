"""Leading quantifier blocks in `check` collapse into one emptiness test.

Reference: the unoptimized route, i.e. building the automaton of the whole
sentence (every quantifier projected) and testing it for emptiness, which is
what `check` did before and what `evaluate` still does. The tests cover the
string API, the symbolic API, the word engine (Büchi arithmetic on Z) and the
tree engine (Skolem arithmetic), plus known truth values and brute-force
witnesses.
"""
import itertools
import random

import pytest
from nltk.sem import logic

from autstr.arithmetic import BuechiArithmeticZ
from autstr.tree_arithmetic import SkolemArithmetic
from autstr.utils.logic import leading_block_query


# ----------------------------------------------------------------------
# helpers: random prefix sentences as an abstract spec, rendered twice
# ----------------------------------------------------------------------
def _spec_vars(m):
    if m[0] == 'atom':
        return set(m[2])
    return set().union(*(_spec_vars(a) for a in m[1:]))


def _random_matrix(rng, atoms, depth=2):
    if depth == 0 or rng.random() < 0.3:
        rel, arity = rng.choice(atoms)
        return ('atom', rel, tuple(rng.choice('xyz') for _ in range(arity)))
    op = rng.choice(['and', 'or', 'not'])
    if op == 'not':
        return ('not', _random_matrix(rng, atoms, depth - 1))
    return (op, _random_matrix(rng, atoms, depth - 1),
            _random_matrix(rng, atoms, depth - 1))


def _specs(atoms, count, seed):
    """Prefixes over x, y, z (every variable occurs in the matrix) with
    leading blocks of both kinds, sometimes mixed."""
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        matrix = _random_matrix(rng, atoms)
        if _spec_vars(matrix) != set('xyz'):
            continue
        kinds = rng.choice([('exists',) * 3, ('all',) * 3,
                            ('exists', 'exists', 'all'),
                            ('all', 'all', 'exists'),
                            ('exists', 'all', 'exists')])
        out.append((list(zip(kinds, 'xyz')), matrix))
    return out


def _render(m):
    if m[0] == 'atom':
        return f"{m[1]}({','.join(m[2])})"
    if m[0] == 'not':
        return f"-({_render(m[1])})"
    word = {'and': '&', 'or': '|'}[m[0]]
    return f"({_render(m[1])} {word} {_render(m[2])})"


def _sentence(prefix, matrix):
    text = _render(matrix)
    for kind, var in reversed(prefix):
        text = f"{kind} {var}.({text})"
    return text


def _formula(S, prefix, matrix):
    def build(m):
        if m[0] == 'atom':
            return S.rel(m[1])(*[S.var(v) for v in m[2]])
        if m[0] == 'not':
            return ~build(m[1])
        a, b = build(m[1]), build(m[2])
        return a & b if m[0] == 'and' else a | b
    f = build(matrix)
    for kind, var in reversed(prefix):
        f = f.drop(var) if kind == 'exists' else f.all(var)
    return f


def _reference(pres, text):
    phi = logic.Expression.fromstring(text).simplify()
    pres._materialize_for(phi)
    return not pres._build_automaton(phi).is_empty()


# ----------------------------------------------------------------------
# the helper itself
# ----------------------------------------------------------------------
def _lb(text):
    phi = logic.Expression.fromstring(text).simplify()
    query, expect_empty = leading_block_query(phi)
    return str(query), expect_empty


def test_existential_block_is_peeled():
    assert _lb('exists x.(exists y.(R(x,y)))') == ('R(x,y)', False)
    # only the leading block: the inner universal stays
    query, empty = _lb('exists x.(exists y.(all z.(R(x,y,z))))')
    assert not empty and query.startswith('all z')


def test_universal_sentence_is_negated():
    query, empty = _lb('all x.(all y.(R(x,y)))')
    assert empty and query == '-R(x,y)'


def test_universal_block_with_outer_free_variable_is_kept():
    phi = logic.Expression.fromstring('all x.(R(x,y))').simplify()
    assert leading_block_query(phi) == (phi, False)


def test_other_formulas_are_untouched():
    phi = logic.Expression.fromstring('R(x) & exists y.(S(y))').simplify()
    assert leading_block_query(phi) == (phi, False)


# ----------------------------------------------------------------------
# word engine
# ----------------------------------------------------------------------
@pytest.fixture(scope='module')
def buechi():
    return BuechiArithmeticZ()


WORD_ATOMS = [('Lt', 2), ('A', 3), ('Eq', 2)]
WORD_SPECS = _specs(WORD_ATOMS, 14, seed=7)

KNOWN = [
    ('exists x.(exists y.(Lt(x,y) & Lt(y,x)))', False),
    ('exists x.(exists y.(Lt(x,y)))', True),
    ('all x.(all y.(Lt(x,y) | Lt(y,x) | Eq(x,y)))', True),
    ('all x.(all y.(Lt(x,y)))', False),
    ('all x.(all y.(exists z.(A(x,z,y))))', True),
    ('exists x.(exists y.(exists z.(A(x,y,z) & Lt(x,y) & Lt(y,z))))', True),
    ('exists x.(exists y.(Lt(x,y)))', True),
]


@pytest.mark.parametrize('text,expected', KNOWN)
def test_known_values(buechi, text, expected):
    assert buechi.check(text) is expected
    assert _reference(buechi, text) is expected


def test_free_variables_stay_existential(buechi):
    assert buechi.check('exists x.(Lt(x,y))')       # y free: some y works
    assert buechi.check('all x.(Lt(x,y) | Lt(y,x) | Eq(x,y))')
    assert not buechi.check('all x.(Lt(x,y))')


def _holds(m, env):
    """Python semantics of a matrix over Z."""
    if m[0] == 'atom':
        v = [env[n] for n in m[2]]
        return {'Lt': lambda: v[0] < v[1], 'Eq': lambda: v[0] == v[1],
                'A': lambda: v[0] + v[1] == v[2]}[m[1]]()
    if m[0] == 'not':
        return not _holds(m[1], env)
    f = all if m[0] == 'and' else any
    return f(_holds(a, env) for a in m[1:])


@pytest.mark.parametrize('prefix,matrix', _specs(WORD_ATOMS, 10, seed=21))
def test_block_brute_force(buechi, prefix, matrix):
    """A witness among small integers forces an existential sentence true; a
    counterexample among them forces a universal one false."""
    envs = [dict(zip('xyz', t))
            for t in itertools.product(range(-3, 4), repeat=3)]
    if any(_holds(matrix, e) for e in envs):
        assert buechi.check(_sentence([('exists', v) for v in 'xyz'], matrix))
    if not all(_holds(matrix, e) for e in envs):
        assert not buechi.check(_sentence([('all', v) for v in 'xyz'], matrix))


@pytest.mark.parametrize('prefix,matrix', WORD_SPECS)
def test_string_api_matches_unoptimized(buechi, prefix, matrix):
    text = _sentence(prefix, matrix)
    assert buechi.check(text) == _reference(buechi, text), text


@pytest.fixture(scope='module')
def S_word(buechi):
    return buechi.symbolic()


@pytest.mark.parametrize('prefix,matrix', WORD_SPECS)
def test_symbolic_api_matches_unoptimized(buechi, S_word, prefix, matrix):
    f = _formula(S_word, prefix, matrix)
    assert f.check() == (not S_word.evaluate(f).is_empty())
    assert f.check() == _reference(buechi, _sentence(prefix, matrix))


def test_symbolic_with_constants_and_splices(S_word):
    """Constants go through `updates`: they must survive the shortcut."""
    from autstr.symbolic import FunctionCodec, Signature
    sig = Signature(codec=FunctionCodec(
        lambda n: ['0' if n >= 0 else '1'] + list(format(abs(n), 'b')[::-1]),
        lambda w: None))
    S = BuechiArithmeticZ().symbolic(sig)
    x, y = S.vars('x y')
    three = S.const(3)
    assert S.rel('A')(x, y, three).drop([x, y]).check()
    assert not (S.rel('Lt')(x, three) & S.rel('Lt')(three, x)).drop(x).check()
    assert S.rel('Lt')(x, three).all(x).check() is False
    assert (S.rel('Lt')(x, y) | S.rel('Lt')(y, x) | S.rel('Eq')(x, y)
            ).all([x, y]).check()


# ----------------------------------------------------------------------
# tree engine
# ----------------------------------------------------------------------
@pytest.fixture(scope='module')
def skolem():
    return SkolemArithmetic(max_states=500_000)


TREE_ATOMS = [('M', 3), ('E', 2)]
TREE_SPECS = _specs(TREE_ATOMS, 8, seed=11)

TREE_KNOWN = [
    # N_{>0} under multiplication: 1 is neutral, 2 is not a square
    ('exists x.(all y.(M(x,y,y)))', True),
    ('all x.(exists y.(M(x,x,y)))', True),
    ('all x.(all y.(exists z.(M(x,z,y))))', False),
    ('exists x.(exists y.(M(x,y,x) & -E(y,y)))', False),
    ('exists x.(exists y.(exists z.(M(x,y,z) & -E(x,z) & -E(y,z))))', True),
    ('all x.(all y.(M(x,y,y) | -M(x,y,y)))', True),
]


@pytest.mark.parametrize('text,expected', TREE_KNOWN)
def test_tree_known_values(skolem, text, expected):
    assert skolem.check(text) is expected
    assert _reference(skolem, text) is expected


@pytest.mark.parametrize('prefix,matrix', TREE_SPECS)
def test_tree_string_api_matches_unoptimized(skolem, prefix, matrix):
    text = _sentence(prefix, matrix)
    assert skolem.check(text) == _reference(skolem, text), text


@pytest.fixture(scope='module')
def S_tree(skolem):
    return skolem.symbolic()


@pytest.mark.parametrize('prefix,matrix', TREE_SPECS)
def test_tree_symbolic_api_matches_unoptimized(skolem, S_tree, prefix, matrix):
    f = _formula(S_tree, prefix, matrix)
    assert f.check() == (not S_tree.evaluate(f).is_empty())
    assert f.check() == _reference(skolem, _sentence(prefix, matrix))
