"""The finite-cofinite Boolean algebra of the naturals and its finite powers.

`FiniteCofiniteAlgebra` ``(k)`` presents :math:`FC(\\mathbb{N})^k`, the
:math:`k`-fold direct product of the algebra of finite and cofinite subsets of
:math:`\\mathbb{N}` (the *interval Boolean algebra of* :math:`\\omega`: its
elements are the finite unions of intervals :math:`[a, b)` with
:math:`b \\le \\omega`). Khoussainov, Nies, Rubin and Stephan, *Automatic
Structures: Richness and Limitations*, LICS 2004 / LMCS 3(2) 2007
(arXiv:cs/0703064), characterize the automatic Boolean algebras; the
characterization (the infinite ones are exactly these products up to
isomorphism) was **not read from the paper** by the author of this module and
is quoted from the landscape entry only. Nothing here relies on it. The
presentation below is *new to this library, not copied from a source*; its
correctness is the elementary fact that the operations are pointwise.

**Encoding.** A set :math:`S` is the word :math:`c\\,b_0 b_1 \\dots b_n` where
:math:`c \\in \\{0, 1\\}` is the *tail* value (:math:`c = 1` iff :math:`S` is
cofinite), :math:`b_i = [i \\in S]`, and the last bit differs from :math:`c`
(canonical, so the encoding is injective; the words ``0`` and ``1`` are
:math:`\\emptyset` and :math:`\\mathbb{N}`). Write :math:`b_{-1} = c`. A word
that ended is read as its tail value :math:`c` on the padding, so every
operation is a *pointwise* synchronous automaton that remembers the tails.
Elements are `FCSet` values (``k = 1``) or tuples of ``k`` of them.

    >>> A = FiniteCofiniteAlgebra(1)
    >>> x, y = A.symbolic().vars("x y")
    >>> (FCSet({0}), FCSet({0, 1})) in x.subset(y)
    True

**Vocabulary.** ``Subset``, ``Eq``, ``Union``/``Inter``/``Diff``/``Xor``
(graphs of the operations, output last), ``Compl(x, y)`` (``y`` = complement
of ``x``), the constants ``Zero`` and ``One``, and ``Atom``. Further
formulas: `finite` (finitely many atoms below ``x``) and `equivalent`
(:math:`x \\sim y` iff the symmetric difference has finitely many atoms below
it). Modulo the finite elements :math:`FC(\\mathbb{N})^k` is the finite algebra
:math:`2^k`, so :math:`\\sim` has exactly :math:`2^k` classes; this separates
the powers, which are therefore pairwise non-isomorphic
(`has_at_least_classes`).
"""
from __future__ import annotations

import itertools as it
from dataclasses import dataclass
from typing import Callable, Iterable, List, Tuple, Union

from autstr.composition import direct_product
from autstr.presentations import AutomaticPresentation
from autstr.symbolic import FunctionCodec, Signature
from autstr.utils.automata_tools import partial_dfa

_PAD = '*'


@dataclass(frozen=True, init=False)
class FCSet:
    """A finite or cofinite subset of the naturals.

    ``FCSet({0, 2})`` is :math:`\\{0, 2\\}`; ``FCSet({0, 2}, cofinite=True)``
    is :math:`\\mathbb{N} \\setminus \\{0, 2\\}`. `exceptions` holds the
    elements on which the set differs from its tail (members of a finite set,
    non-members of a cofinite one).
    """
    exceptions: frozenset
    cofinite: bool

    def __init__(self, exceptions: Iterable[int] = (), cofinite: bool = False):
        exceptions = frozenset(exceptions)
        if any(not isinstance(i, int) or i < 0 for i in exceptions):
            raise ValueError(f"not a set of naturals: {sorted(exceptions)}")
        object.__setattr__(self, 'exceptions', exceptions)
        object.__setattr__(self, 'cofinite', bool(cofinite))

    def __contains__(self, n: int) -> bool:
        return (n in self.exceptions) != self.cofinite

    def __and__(self, other: 'FCSet') -> 'FCSet':
        return _combine(self, other, lambda a, b: a and b)

    def __or__(self, other: 'FCSet') -> 'FCSet':
        return _combine(self, other, lambda a, b: a or b)

    def __xor__(self, other: 'FCSet') -> 'FCSet':
        return _combine(self, other, lambda a, b: a != b)

    def __sub__(self, other: 'FCSet') -> 'FCSet':
        return _combine(self, other, lambda a, b: a and not b)

    def __invert__(self) -> 'FCSet':
        return FCSet(self.exceptions, not self.cofinite)

    def __le__(self, other: 'FCSet') -> bool:
        return not (self - other).exceptions and not (self - other).cofinite

    def __repr__(self) -> str:
        return (f"FCSet({sorted(self.exceptions)}"
                f"{', cofinite=True' if self.cofinite else ''})")


def _combine(a: FCSet, b: FCSet, op: Callable[[bool, bool], bool]) -> FCSet:
    """Pointwise combination, the reference model of the automata."""
    tail = op(a.cofinite, b.cofinite)
    window = a.exceptions | b.exceptions
    return FCSet({i for i in window if op(i in a, i in b) != tail}, tail)


def _component_word(value: FCSet) -> List[str]:
    """The canonical word of one factor: tail bit, then bits up to the last
    exception."""
    tail = int(value.cofinite)
    top = max(value.exceptions, default=-1)
    return [str(tail)] + [str(tail ^ (i in value.exceptions))
                          for i in range(top + 1)]


def _word_component(word: Iterable[str]) -> FCSet:
    letters = [c for c in word if c != _PAD]
    tail = letters[0]
    return FCSet({i for i, c in enumerate(letters[1:]) if c != tail},
                 tail == '1')


def _flatten(letter, k: int) -> List[str]:
    """The k base letters inside a (left-nested) product letter."""
    if k == 1:
        return [letter]
    return _flatten(letter[0], k - 1) + [letter[1]]


def _nest(letters: List[str]):
    letter = letters[0]
    for nxt in letters[1:]:
        letter = (letter, nxt)
    return letter


def _universe(alphabet) -> 'SparseDFA':
    """Canonical words: a tail bit, then bits whose last one differs from it
    (the word may be just the tail)."""
    table = {'s': {('0',): 'ok0', ('1',): 'ok1'}}
    for c, d in (('0', '1'), ('1', '0')):
        table[f'ok{c}'] = {(c,): f'mid{c}', (d,): f'ok{c}', (_PAD,): f'pad{c}'}
        table[f'mid{c}'] = {(c,): f'mid{c}', (d,): f'ok{c}'}
        table[f'pad{c}'] = {(_PAD,): f'pad{c}'}
    # `ok_c` records "the last bit seen is not c" (the tail itself, when no bit
    # follows): bit c leaves it for `mid_c`, whose word must not end there.
    return partial_dfa(alphabet, 1, table, initial='s',
                       final={'ok0', 'ok1', 'pad0', 'pad1'})


def _pointwise(alphabet, arity: int, holds: Callable[..., bool]):
    """The relation that ``holds`` of the bits at every position.

    The first letter of each tape is its tail, and a tape that has ended is
    read as that tail, so the state is just the tuple of tails.
    """
    table = {'s': {}}
    for bits in it.product((0, 1), repeat=arity):
        if holds(*bits):
            table['s'][tuple(map(str, bits))] = 't' + ''.join(map(str, bits))
    for tails in it.product((0, 1), repeat=arity):
        name = 't' + ''.join(map(str, tails))
        row = table.setdefault(name, {})
        for letters in it.product('01' + _PAD, repeat=arity):
            if all(c == _PAD for c in letters):
                continue
            bits = [t if c == _PAD else int(c) for c, t in zip(letters, tails)]
            if holds(*bits):
                row[letters] = name
    return partial_dfa(alphabet, arity, table, initial='s',
                       final={name for name in table if name != 's'})


#: relation name -> (arity, bit predicate), the vocabulary of one factor
_RELATIONS = {
    'Eq': (2, lambda x, y: x == y),
    'Subset': (2, lambda x, y: x <= y),
    'Union': (3, lambda x, y, z: z == (x | y)),
    'Inter': (3, lambda x, y, z: z == (x & y)),
    'Diff': (3, lambda x, y, z: z == (x & (1 - y))),
    'Xor': (3, lambda x, y, z: z == (x ^ y)),
    'Compl': (2, lambda x, y: y == 1 - x),
    'Zero': (1, lambda x: x == 0),
    'One': (1, lambda x: x == 1),
}


def _factor() -> AutomaticPresentation:
    """One copy of :math:`FC(\\mathbb{N})`."""
    alphabet = {'0', '1', _PAD}
    automata = {'U': _universe(alphabet)}
    for name, (arity, holds) in _RELATIONS.items():
        automata[name] = _pointwise(alphabet, arity, holds)
    return AutomaticPresentation(automata, padding_symbol=_PAD)


class FiniteCofiniteAlgebra(AutomaticPresentation):
    """:math:`FC(\\mathbb{N})^k`, the k-fold product of the finite-cofinite
    algebra of :math:`\\mathbb{N}`, as a word-automatic Boolean algebra.

    The presentation is new to this library (not taken from a source); see the
    module docstring for the encoding and for the relation to Khoussainov,
    Nies, Rubin and Stephan (LMCS 2007). The product is the synchronous
    `autstr.composition.direct_product` of ``k`` copies, so the relations act
    componentwise. Elements are `FCSet` (``k = 1``) or ``k``-tuples of them.

    :param k: number of factors, at least 1.
    """

    def __init__(self, k: int = 1) -> None:
        if k < 1:
            raise ValueError("k must be at least 1")
        built = _factor()
        for _ in range(k - 1):
            built = direct_product(built, _factor())
        super().__init__(built.automata, padding_symbol=built.padding_symbol,
                         enforce_consistency=False)
        self.k = k
        # an atom: nonzero, and every element below it is 0 or itself
        self.update(Atom="not Zero(x) and all y.(not Subset(y, x) or "
                         "Zero(y) or Eq(y, x))")

    # -- element codec -------------------------------------------------
    def encode(self, value: Union[FCSet, Tuple[FCSet, ...]]) -> List:
        """The word of an element; for ``k > 1`` its components are padded
        letterwise with the factor padding symbol."""
        parts = (value,) if self.k == 1 else (
            tuple(value) if isinstance(value, (tuple, list)) else (value,))
        if len(parts) != self.k or not all(isinstance(p, FCSet) for p in parts):
            raise ValueError(f"expected {self.k} FCSet component(s), got {value!r}")
        words = [_component_word(p) for p in parts]
        length = max(map(len, words))
        words = [w + [_PAD] * (length - len(w)) for w in words]
        if self.k == 1:
            return words[0]
        return [_nest(list(column)) for column in zip(*words)]

    def decode(self, word) -> Union[FCSet, Tuple[FCSet, ...]]:
        """The element a word encodes (inverse of `encode`)."""
        if self.k == 1:
            return _word_component(word)
        columns = [_flatten(letter, self.k) for letter in word]
        return tuple(_word_component(col) for col in zip(*columns))

    def default_signature(self) -> Signature:
        """``+`` union, ``*`` intersection, ``-`` difference; methods
        ``subset``, ``eq``, ``compl_of``, ``is_zero``, ``is_one``, ``atom``,
        and ``xor`` is the function ``Xor`` reached as ``@``."""
        signature = Signature(codec=FunctionCodec(self.encode, self.decode))
        signature.function('union', graph='Union', out=2)
        signature.function('inter', graph='Inter', out=2)
        signature.function('diff', graph='Diff', out=2)
        signature.function('xor', graph='Xor', out=2)
        signature.operator('+', 'union')
        signature.operator('*', 'inter')
        signature.operator('-', 'diff')
        signature.operator('@', 'xor')
        signature.operator('eq', 'Eq')
        signature.operator('subset', 'Subset')
        signature.operator('compl_of', 'Compl')
        signature.operator('is_zero', 'Zero')
        signature.operator('is_one', 'One')
        signature.operator('atom', 'Atom')
        return signature

    # -- invariants ----------------------------------------------------
    def finite(self, x):
        """``Fin(x)``: only finitely many atoms lie below ``x`` (symbolic
        formula in the term ``x``). Exactly the elements whose tails are all 0
        satisfy it."""
        (a,) = x.ctx.vars('fin_atom')
        return ~(a.atom() & a.subset(x)).exinf(a)

    def equivalent(self, x, y):
        """``x ~ y``: ``Fin(x Δ y)``, equality modulo finite difference."""
        (d,) = x.ctx.vars('equiv_delta')
        return ((x @ y).eq(d) & self.finite(d)).drop(d)

    def has_at_least_classes(self, n: int) -> bool:
        """Whether there are ``n`` pairwise non-equivalent elements
        (a first-order sentence). It holds iff ``n <= 2**k``."""
        S = self.symbolic()
        xs = [S.vars(f'cls{i}')[0] for i in range(n)]
        if n < 2:
            return n >= 0
        # compile ~ once and reuse it for every pair
        ea, eb = S.vars('equiv_a equiv_b')
        equiv = self.equivalent(ea, eb).materialize('Equiv')
        # quantify innermost-first, so that no formula has more than n - 1
        # free variables: psi_m = exists x_m (x_m ~/ x_i for i < m, psi_{m+1})
        psi = None
        for m in reversed(range(n)):
            body = psi
            for i in range(m):
                part = ~equiv.substitute(equiv_a=xs[i], equiv_b=xs[m])
                body = part if body is None else body & part
            psi = body.drop(xs[m])
        return psi.check()

    def __repr__(self) -> str:
        return (f"FCSet({sorted(self.exceptions)}"
                f"{', cofinite=True' if self.cofinite else ''})")


def _combine(a: FCSet, b: FCSet, op: Callable[[bool, bool], bool]) -> FCSet:
    """Pointwise combination, the reference model of the automata."""
    tail = op(a.cofinite, b.cofinite)
    window = a.exceptions | b.exceptions
    return FCSet({i for i in window if op(i in a, i in b) != tail}, tail)


def _component_word(value: FCSet) -> List[str]:
    """The canonical word of one factor: tail bit, then bits up to the last
    exception."""
    tail = int(value.cofinite)
    top = max(value.exceptions, default=-1)
    return [str(tail)] + [str(tail ^ (i in value.exceptions))
                          for i in range(top + 1)]


def _word_component(word: Iterable[str]) -> FCSet:
    letters = [c for c in word if c != _PAD]
    tail = letters[0]
    return FCSet({i for i, c in enumerate(letters[1:]) if c != tail},
                 tail == '1')


def _flatten(letter, k: int) -> List[str]:
    """The k base letters inside a (left-nested) product letter."""
    if k == 1:
        return [letter]
    return _flatten(letter[0], k - 1) + [letter[1]]


def _nest(letters: List[str]):
    letter = letters[0]
    for nxt in letters[1:]:
        letter = (letter, nxt)
    return letter


def _universe(alphabet) -> 'SparseDFA':
    """Canonical words: a tail bit, then bits whose last one differs from it
    (the word may be just the tail)."""
    table = {'s': {('0',): 'ok0', ('1',): 'ok1'}}
    for c, d in (('0', '1'), ('1', '0')):
        table[f'ok{c}'] = {(c,): f'mid{c}', (d,): f'ok{c}', (_PAD,): f'pad{c}'}
        table[f'mid{c}'] = {(c,): f'mid{c}', (d,): f'ok{c}'}
        table[f'pad{c}'] = {(_PAD,): f'pad{c}'}
    # `ok_c` records "the last bit seen is not c" (the tail itself, when no bit
    # follows): bit c leaves it for `mid_c`, whose word must not end there.
    return partial_dfa(alphabet, 1, table, initial='s',
                       final={'ok0', 'ok1', 'pad0', 'pad1'})


def _pointwise(alphabet, arity: int, holds: Callable[..., bool]):
    """The relation that ``holds`` of the bits at every position.

    The first letter of each tape is its tail, and a tape that has ended is
    read as that tail, so the state is just the tuple of tails.
    """
    table = {'s': {}}
    for bits in it.product((0, 1), repeat=arity):
        if holds(*bits):
            table['s'][tuple(map(str, bits))] = 't' + ''.join(map(str, bits))
    for tails in it.product((0, 1), repeat=arity):
        name = 't' + ''.join(map(str, tails))
        row = table.setdefault(name, {})
        for letters in it.product('01' + _PAD, repeat=arity):
            if all(c == _PAD for c in letters):
                continue
            bits = [t if c == _PAD else int(c) for c, t in zip(letters, tails)]
            if holds(*bits):
                row[letters] = name
    return partial_dfa(alphabet, arity, table, initial='s',
                       final={name for name in table if name != 's'})


#: relation name -> (arity, bit predicate), the vocabulary of one factor
_RELATIONS = {
    'Eq': (2, lambda x, y: x == y),
    'Subset': (2, lambda x, y: x <= y),
    'Union': (3, lambda x, y, z: z == (x | y)),
    'Inter': (3, lambda x, y, z: z == (x & y)),
    'Diff': (3, lambda x, y, z: z == (x & (1 - y))),
    'Xor': (3, lambda x, y, z: z == (x ^ y)),
    'Compl': (2, lambda x, y: y == 1 - x),
    'Zero': (1, lambda x: x == 0),
    'One': (1, lambda x: x == 1),
}


def _factor() -> AutomaticPresentation:
    """One copy of :math:`FC(\\mathbb{N})`."""
    alphabet = {'0', '1', _PAD}
    automata = {'U': _universe(alphabet)}
    for name, (arity, holds) in _RELATIONS.items():
        automata[name] = _pointwise(alphabet, arity, holds)
    return AutomaticPresentation(automata, padding_symbol=_PAD)


class FiniteCofiniteAlgebra(AutomaticPresentation):
    """:math:`FC(\\mathbb{N})^k`, the k-fold product of the finite-cofinite
    algebra of :math:`\\mathbb{N}`, as a word-automatic Boolean algebra.

    The presentation is new to this library (not taken from a source); see the
    module docstring for the encoding and for the relation to Khoussainov,
    Nies, Rubin and Stephan (LMCS 2007). The product is the synchronous
    `autstr.composition.direct_product` of ``k`` copies, so the relations act
    componentwise. Elements are `FCSet` (``k = 1``) or ``k``-tuples of them.

    :param k: number of factors, at least 1.
    """

    def __init__(self, k: int = 1) -> None:
        if k < 1:
            raise ValueError("k must be at least 1")
        built = _factor()
        for _ in range(k - 1):
            built = direct_product(built, _factor())
        super().__init__(built.automata, padding_symbol=built.padding_symbol,
                         enforce_consistency=False)
        self.k = k
        # an atom: nonzero, and every element below it is 0 or itself
        self.update(Atom="not Zero(x) and all y.(not Subset(y, x) or "
                         "Zero(y) or Eq(y, x))")

    # -- element codec -------------------------------------------------
    def encode(self, value: Union[FCSet, Tuple[FCSet, ...]]) -> List:
        """The word of an element; for ``k > 1`` its components are padded
        letterwise with the factor padding symbol."""
        parts = (value,) if self.k == 1 else (
            tuple(value) if isinstance(value, (tuple, list)) else (value,))
        if len(parts) != self.k or not all(isinstance(p, FCSet) for p in parts):
            raise ValueError(f"expected {self.k} FCSet component(s), got {value!r}")
        words = [_component_word(p) for p in parts]
        length = max(map(len, words))
        words = [w + [_PAD] * (length - len(w)) for w in words]
        if self.k == 1:
            return words[0]
        return [_nest(list(column)) for column in zip(*words)]

    def decode(self, word) -> Union[FCSet, Tuple[FCSet, ...]]:
        """The element a word encodes (inverse of `encode`)."""
        if self.k == 1:
            return _word_component(word)
        columns = [_flatten(letter, self.k) for letter in word]
        return tuple(_word_component(col) for col in zip(*columns))

    def default_signature(self) -> Signature:
        """``+`` union, ``*`` intersection, ``-`` difference; methods
        ``subset``, ``eq``, ``compl_of``, ``is_zero``, ``is_one``, ``atom``,
        and ``xor`` is the function ``Xor`` reached as ``@``."""
        signature = Signature(codec=FunctionCodec(self.encode, self.decode))
        signature.function('union', graph='Union', out=2)
        signature.function('inter', graph='Inter', out=2)
        signature.function('diff', graph='Diff', out=2)
        signature.function('xor', graph='Xor', out=2)
        signature.operator('+', 'union')
        signature.operator('*', 'inter')
        signature.operator('-', 'diff')
        signature.operator('@', 'xor')
        signature.operator('eq', 'Eq')
        signature.operator('subset', 'Subset')
        signature.operator('compl_of', 'Compl')
        signature.operator('is_zero', 'Zero')
        signature.operator('is_one', 'One')
        signature.operator('atom', 'Atom')
        return signature

    # -- invariants ----------------------------------------------------
    def finite(self, x):
        """``Fin(x)``: only finitely many atoms lie below ``x`` (symbolic
        formula in the term ``x``). Exactly the elements whose tails are all 0
        satisfy it."""
        (a,) = x.ctx.vars('fin_atom')
        return ~(a.atom() & a.subset(x)).exinf(a)

    def equivalent(self, x, y):
        """``x ~ y``: ``Fin(x Δ y)``, equality modulo finite difference."""
        (d,) = x.ctx.vars('equiv_delta')
        return ((x @ y).eq(d) & self.finite(d)).drop(d)

    def has_at_least_classes(self, n: int) -> bool:
        """Whether there are ``n`` pairwise non-equivalent elements
        (a first-order sentence). It holds iff ``n <= 2**k``."""
        S = self.symbolic()
        xs = [S.vars(f'cls{i}')[0] for i in range(n)]
        if n < 2:
            return n >= 0
        # compile ~ once and reuse it for every pair
        ea, eb = S.vars('equiv_a equiv_b')
        equiv = self.equivalent(ea, eb).materialize('Equiv')
        phi = None
        for i, j in it.combinations(range(n), 2):
            part = ~equiv.substitute(equiv_a=xs[i], equiv_b=xs[j])
            phi = part if phi is None else phi & part
        return phi.drop(xs).check()

    def __repr__(self) -> str:
        return f"<FiniteCofiniteAlgebra k={self.k}>"
