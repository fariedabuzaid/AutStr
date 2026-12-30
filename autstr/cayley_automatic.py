"""Automatic and Cayley-graph-automatic groups.

A group ``G`` with a finite generating set ``X`` is *Cayley graph automatic*
(Kharlampovich–Khoussainov–Miasnikov, *From automatic structures to automatic
groups*, Groups Geom. Dyn. 8 (2014), Def. 6.1/6.4, arXiv:1107.3645) when its
Cayley graph is an automatic graph: there are a regular language ``R`` over some
finite alphabet Σ (which need not be ``X``) and a surjection ``ν : R → G`` such
that the equality ``{(u, v) : ν(u) = ν(v)}`` and, for every generator ``x``, the
multiplier ``E_x = {(u, v) : ν(u)·x = ν(v)}`` are synchronous rational. If the
language is a set of normal forms over ``X`` and the multipliers satisfy the
fellow-traveller property, this is Thurston's *automatic group* (Epstein et al.,
*Word Processing in Groups*, 1992; not read, the definition is taken from KKM).

`cayley_automatic_group` takes exactly that data and returns a
`CayleyAutomaticGroup`: the Cayley graph as an `AutomaticPresentation`
(elements = ``R`` modulo equality, through the quotient interpretation of
`autstr.interpretations`), the word problem, the first-order axiom checks that
the supplied automata are consistent, and the usual FO questions about the group
(commutation, orders, …).

Prominent groups come with their automata built in, so no automaton has to be
supplied:

* `free_group(n)` — the free group Fₙ, reduced words over ``a, A, b, B, …``
  (``A = a⁻¹``); language and multipliers are the standard ones.
* `free_abelian_group(n)` — ℤⁿ, in a synchronous "unary column" normal form.
* `lamplighter_group()` — ℤ₂≀ℤ with generators ``a`` (toggle the lamp under
  the lamplighter) and ``t``/``T`` (step right/left); KKM Thm 10.6 states that
  wreath products of finite groups by ℤ are graph automatic. The language used
  here is the one of this module (new, not copied from the paper): see
  `lamplighter_group`.

* `heisenberg_group()` — H₃(ℤ) (KKM Example 6.6), coordinates ``(a, b, c)`` in
  two's-complement binary, one tape per coordinate; the multipliers are carry
  automata derived from the matrix law (the paper gives none).

BS(1, n) is *not* included: its automata have not been verified against the
group law, and an unverified presentation is worse than none.

What `check_group_axioms` decides. The structure is the Cayley graph of a group
only if (1) ``Eq`` is an equivalence, (2) every ``E_x`` is compatible with it,
(3) every ``E_x`` is total and functional on classes (right multiplication by
``x`` is a map), (4) it is bijective (``x`` is invertible in the generated
group) and (5) ``E_{x⁻¹}`` is the converse of ``E_x`` for the declared inverse
pairs. These are first-order sentences and are *decided*. Given them, the
multipliers are permutations of the vertices, and the structure is the Cayley
graph of the group they generate exactly when that action is *regular*. The
two remaining global conditions are not first-order and are not decided:
(a) the graph is connected (every element is a product of generators; two
disjoint copies of a Cayley graph pass every check above), and (b) the action
is free (a word that fixes one vertex fixes all). Both hold for the built-in
groups by construction and are the user's obligation for supplied automata. The tree-automatic counterpart is not part of this module.
"""
from __future__ import annotations

from collections import deque
from typing import (Dict, Hashable, Iterable, List, Mapping, Optional,
                    Sequence, Tuple)

from autstr.infinite_graphs import InfiniteGraph
from autstr.presentations import AutomaticPresentation
from autstr.sparse_automata import SparseDFA
from autstr.symbolic import FunctionCodec
from autstr.utils.automata_tools import partial_dfa

Word = Sequence[Hashable]


def _all(variables: Sequence[str], body: str) -> str:
    for v in reversed(variables):
        body = f'all {v}.({body})'
    return body


def _exists(variables: Sequence[str], body: str) -> str:
    for v in reversed(variables):
        body = f'exists {v}.({body})'
    return body


def _diagonal(letters: Iterable[Hashable], alphabet) -> SparseDFA:
    """The equality ``{(w, w)}`` of an injective presentation."""
    return partial_dfa(alphabet, 2, {'s': {(a, a): 's' for a in letters}},
                       initial='s', final={'s'})


class CayleyAutomaticGroup:
    """A group given by a (graph-)automatic structure on its Cayley graph.

    Build it with `cayley_automatic_group` or one of the named factories.

    :ivar raw: the `AutomaticPresentation` over the language ``R`` itself, with
        relations ``Eq`` and ``E_<x>``; the axioms are checked here, since this
        is where a wrong equality automaton can be seen.
    :ivar presentation: the Cayley graph: ``raw`` itself when the equality is
        the identity, otherwise its quotient (one shortlex-least word per
        group element). Relations ``Eq`` and ``E_<x>`` for every generator.
    """

    def __init__(self, generators: Sequence[str], raw: AutomaticPresentation,
                 presentation: AutomaticPresentation,
                 inverses: Mapping[str, str], identity: Optional[Word] = None,
                 codec=None, name: str = 'group') -> None:
        self.generators = list(generators)
        self.raw = raw
        self.presentation = presentation
        self.inverses = dict(inverses)
        self.identity = None if identity is None else list(identity)
        self.codec = codec
        self.name = name

    # -- the Cayley graph ------------------------------------------------
    @staticmethod
    def relation_name(x: str) -> str:
        """The relation symbol of the multiplier of generator `x`."""
        return f'E_{x}'

    def graph(self, generator: Optional[str] = None) -> InfiniteGraph:
        """The Cayley graph as an `InfiniteGraph`.

        :param generator: the directed ``x``-edges ``g → g·x``; with no
            argument, the undirected Cayley graph (all generators, both
            directions), whose edge relation is ``Edge``.
        """
        if generator is not None:
            self._require(generator)
            return InfiniteGraph(self.presentation,
                                 edge=self.relation_name(generator),
                                 directed=True, codec=self.codec)
        if 'Edge' not in self.presentation.get_relation_symbols():
            terms = [f'{self.relation_name(x)}(x,y) | '
                     f'{self.relation_name(x)}(y,x)' for x in self.generators]
            # no generators (the trivial group): the empty edge relation
            self.presentation.update(
                Edge=' | '.join(terms) or 'Eq(x,y) & not Eq(x,y)')
        return InfiniteGraph(self.presentation, edge='Edge', codec=self.codec)

    def symbolic(self, signature=None):
        """Symbolic interface of the undirected Cayley graph."""
        return self.graph().symbolic(signature)

    def check(self, phi) -> bool:
        """Truth of a first-order sentence over the Cayley graph (relations
        ``Eq`` and ``E_<x>``)."""
        return self.presentation.check(phi)

    def evaluate(self, phi):
        """The automaton of the satisfying assignments of a formula."""
        return self.presentation.evaluate(phi)

    def _require(self, x: str) -> None:
        if x not in self.generators:
            raise ValueError(f"{x!r} is not a generator; generators are "
                             f"{self.generators}")

    # -- words -----------------------------------------------------------
    def _columns(self, *words: Word) -> list:
        pad = self.raw.padding_symbol
        length = max((len(w) for w in words), default=0)
        return [tuple(w[i] if i < len(w) else pad for w in words)
                for i in range(length)]

    def _is_word(self, u: Word) -> bool:
        """Whether `u` is a plain word over the letters of the language
        (no padding symbol, no unknown letter)."""
        pad = self.raw.padding_symbol
        letters = set(self.raw.sigma)
        return all(c != pad and c in letters for c in u)

    def word_problem(self, u: Word, v: Word) -> bool:
        """Whether the words `u`, `v` over the alphabet of the language denote
        the same group element: one run of the equality automaton, linear in
        ``|u| + |v|``. Both must be in the language (otherwise the answer is
        ``False``).

        For words over the *generators* the bound is quadratic (KKM Thm 8.1);
        compute the normal form with `evaluate_word` first.
        """
        u, v = list(u), list(v)
        if not (self.in_language(u) and self.in_language(v)):
            return False
        return self.raw.relation('Eq').accepts(self._columns(u, v))

    def in_language(self, u: Word) -> bool:
        """Whether `u` is a word of the regular language ``R``."""
        u = list(u)
        return self._is_word(u) and self.raw.relation('U').accepts(u)

    def multiply(self, u: Word, x: str) -> list:
        """A word ``v`` of the language with ``ν(v) = ν(u)·x``, found by a
        breadth-first search in the multiplier automaton (so the shortest
        one). Raises `ValueError` if there is none, i.e. `u` is outside the
        language or the multiplier is not total."""
        self._require(x)
        if not self.in_language(u):
            raise ValueError(f"{list(u)!r} is not a word of the language")
        dfa = self.raw.relation(self.relation_name(x))
        pad = self.raw.padding_symbol
        letters = [s for s in self.raw.sigma if s != pad]
        u = list(u)
        n = len(u)
        # node: (automaton state, position in u, whether v has ended)
        start = (int(dfa.start_state), 0, False)
        # 0-1 BFS: an output letter costs 1, padding costs 0, so the first
        # accepting node popped carries the shortest output word
        parent = {start: None}
        dist = {start: 0}
        queue = deque([start])
        settled = set()
        while queue:
            node = queue.popleft()
            if node in settled:
                continue
            settled.add(node)
            state, i, done = node
            if i == n and dfa.is_accepting[state]:
                word = []
                while parent[node] is not None:
                    node, letter = parent[node]
                    if letter is not None:
                        word.append(letter)
                return word[::-1]
            left = u[i] if i < n else pad
            if done:
                choices = [pad]
            elif i < n:
                choices = letters + [pad]
            else:
                choices = letters
            for y in choices:
                nxt = int(dfa.transition(
                    state, dfa.encode_symbol((left, y))))
                child = (nxt, min(i + 1, n), done or y == pad)
                cost = dist[node] + (0 if y == pad else 1)
                if cost < dist.get(child, cost + 1):
                    dist[child] = cost
                    parent[child] = (node, None if y == pad else y)
                    if y == pad:
                        queue.appendleft(child)
                    else:
                        queue.append(child)
        raise ValueError(f"no word v with ν(v) = ν(u)·{x} "
                         f"(is u in the language?)")

    def evaluate_word(self, generators: Sequence[str],
                      start: Optional[Word] = None) -> list:
        """The language word of ``ν(start)·x₁⋯x_k`` (default start: the
        identity, which the group must declare)."""
        if start is None:
            if self.identity is None:
                raise ValueError("this group declares no identity word; "
                                 "pass `start`")
            start = self.identity
        word = list(start)
        for x in generators:
            word = self.multiply(word, x)
        return word

    # -- first-order questions -------------------------------------------
    def word_is_identity(self, generators: Sequence[str]) -> bool:
        """Whether the product of the generators (a word over ``X``) is the
        identity: ``∀g. g·x₁⋯x_k = g`` (equivalent to ``∃g`` in a group)."""
        k = len(generators)
        for x in generators:
            self._require(x)
        if k == 0:
            return True
        ys = ['y%d' % i for i in range(1, k)]
        chain = ['x'] + ys + ['z']
        # nest the quantifiers along the path, innermost last step first, so
        # that no intermediate formula has more than three free variables
        path = f'{self.relation_name(generators[-1])}({chain[-2]},z)'
        for g, a, b in reversed(list(zip(generators[:-1], chain, chain[1:]))):
            path = f'exists {b}.({self.relation_name(g)}({a},{b}) & {path})'
        return self.presentation.check(
            _all(['x', 'z'], f'(({path}) -> Eq(x,z))'))

    def order_divides(self, generator: str, n: int) -> bool:
        """Whether ``x^n = 1`` for the generator `x` (n ≥ 1)."""
        if n < 1:
            raise ValueError("n must be >= 1")
        return self.word_is_identity([generator] * n)

    def commute(self, x: str, y: str) -> bool:
        """Whether the generators `x`, `y` commute: ``g·x·y = g·y·x``."""
        self._require(x)
        self._require(y)
        ex, ey = self.relation_name(x), self.relation_name(y)
        # two nested quantifiers inside two outer ones keep at most three
        # tapes alive at a time, which matters for wide alphabets
        return self.presentation.check(_all(
            ['p', 'r'],
            f'(exists q.({ex}(p,q) & {ey}(q,r))) -> '
            f'(exists s.({ey}(p,s) & {ex}(s,r)))'))

    def is_abelian(self) -> bool:
        """Whether the group is abelian: its generators commute pairwise."""
        gens = self.generators
        return all(self.commute(x, y) for i, x in enumerate(gens)
                   for y in gens[i + 1:])

    # -- the axioms --------------------------------------------------------
    def check_group_axioms(self) -> Dict[str, bool]:
        """Decide the first-order conditions under which the supplied automata
        form the Cayley graph of a group generated by the generators (see the
        module docstring for what is *not* covered). The sentences are
        evaluated over the language itself, before the quotient.

        :return: ``{description: truth value}``; all ``True`` iff consistent.
            Use `axioms_hold` for the conjunction.
        """
        p = self.raw
        report: Dict[str, bool] = {}
        # every other check is universal and would hold vacuously on R = ∅
        report['R is non-empty'] = p.check('exists x.(Eq(x,x))')
        report['Eq is reflexive'] = p.check(_all(['x'], 'Eq(x,x)'))
        report['Eq is symmetric'] = p.check(
            _all(['x', 'y'], 'Eq(x,y) -> Eq(y,x)'))
        report['Eq is transitive'] = p.check(
            _all(['x', 'y', 'z'], '(Eq(x,y) & Eq(y,z)) -> Eq(x,z)'))
        for g in self.generators:
            e = self.relation_name(g)
            report[f'{e} respects Eq on its source'] = p.check(_all(
                ['x', 'y', 'z'], f'(Eq(x,z) & {e}(x,y)) -> {e}(z,y)'))
            report[f'{e} respects Eq on its target'] = p.check(_all(
                ['x', 'y', 'z'], f'({e}(x,y) & Eq(y,z)) -> {e}(x,z)'))
            report[f'{e} is total'] = p.check(
                _all(['x'], _exists(['y'], f'{e}(x,y)')))
            report[f'{e} is functional'] = p.check(_all(
                ['x', 'y', 'z'], f'({e}(x,y) & {e}(x,z)) -> Eq(y,z)'))
            report[f'{e} is injective'] = p.check(_all(
                ['x', 'y', 'z'], f'({e}(x,z) & {e}(y,z)) -> Eq(x,y)'))
            report[f'{e} is onto'] = p.check(
                _all(['y'], _exists(['x'], f'{e}(x,y)')))
        for g, h in self.inverses.items():
            if g > h and self.inverses.get(h) == g:
                continue                     # each pair once
            eg, eh = self.relation_name(g), self.relation_name(h)
            report[f'{eh} is the converse of {eg}'] = p.check(_all(
                ['x', 'y'], f'({eg}(x,y) -> {eh}(y,x)) & '
                            f'({eh}(y,x) -> {eg}(x,y))'))
        return report

    def axioms_hold(self) -> bool:
        """Whether every check of `check_group_axioms` passes."""
        return all(self.check_group_axioms().values())

    def __repr__(self):
        return (f"<CayleyAutomaticGroup {self.name}, "
                f"generators={self.generators}>")


def cayley_automatic_group(generators: Sequence[str], language: SparseDFA,
                           equality: Optional[SparseDFA],
                           multipliers: Mapping[str, SparseDFA], *,
                           padding: Hashable = '*',
                           inverses: Optional[Mapping[str, str]] = None,
                           identity: Optional[Word] = None,
                           codec=None,
                           name: str = 'group') -> CayleyAutomaticGroup:
    """The Cayley graph of a group from the data of a graph-automatic structure
    (KKM 2014, Def. 6.1/6.4; Epstein et al. 1992 for automatic groups).

    :param generators: names of the generators (identifiers, since the
        multiplier of ``x`` becomes the relation ``E_x``).
    :param language: DFA (arity 1) for the regular language ``R``; its base
        alphabet must contain `padding`.
    :param equality: DFA (arity 2) for ``{(u, v) ∈ R² : ν(u) = ν(v)}``, or
        ``None`` when ``ν`` is injective (equality is then the identity and no
        quotient is taken). Otherwise elements are the classes, represented by
        their shortlex-least word (`autstr.interpretations`).
    :param multipliers: ``{x: DFA}`` (arity 2), ``E_x = {(u, v) : ν(u)·x = ν(v)}``.
    :param padding: the padding symbol of the convolution.
    :param inverses: ``{x: y}`` declaring ``y = x⁻¹`` (checked by
        `CayleyAutomaticGroup.check_group_axioms`; need not be symmetric).
    :param identity: a word of the language denoting the neutral element
        (enables `CayleyAutomaticGroup.evaluate_word`).
    :param codec: optional element codec for the graphs.
    :return: a `CayleyAutomaticGroup`. Nothing is trusted: call
        `check_group_axioms` to validate user-supplied automata.
    """
    generators = list(generators)
    for x in generators:
        if not isinstance(x, str) or not x.isidentifier():
            raise ValueError(f"generator names must be identifiers, got {x!r}")
    missing = [x for x in generators if x not in multipliers]
    if missing:
        raise ValueError(f"no multiplier automaton for {missing}")
    if len(set(generators)) != len(generators):
        raise ValueError("duplicate generator names")
    inverses = dict(inverses or {})
    for x, y in inverses.items():
        if x not in generators or y not in generators:
            raise ValueError(f"inverse pair {x!r} -> {y!r} names an "
                             f"unknown generator")

    if isinstance(padding, int) and not isinstance(padding, bool) \
            and padding == -1:
        # the automata helpers use -1 as their own "no padding" sentinel
        raise ValueError("padding=-1 is reserved; choose another symbol")
    alphabet = set(language.base_alphabet)
    if padding not in alphabet:
        raise ValueError(f"the language's alphabet must contain the padding "
                         f"symbol {padding!r}")
    tapes = [('language', language, 1)]
    if equality is not None:
        tapes.append(('equality', equality, 2))
    tapes += [(f'multiplier of {x!r}', multipliers[x], 2) for x in generators]
    for what, dfa, arity in tapes:
        if dfa.symbol_arity != arity:
            raise ValueError(f"the {what} must have {arity} tape(s), "
                             f"got {dfa.symbol_arity}")
    injective = equality is None
    if injective:
        equality = _diagonal([s for s in alphabet if s != padding], alphabet)

    automata = {'U': language, 'Eq': equality}
    for x in generators:
        automata[CayleyAutomaticGroup.relation_name(x)] = multipliers[x]
    raw = AutomaticPresentation(automata, padding_symbol=padding)

    if injective:
        presentation = raw
    else:
        from autstr.interpretations import interpret
        relations = {'Eq': 'Eq(x,y)'}
        relations.update({CayleyAutomaticGroup.relation_name(x):
                          f'{CayleyAutomaticGroup.relation_name(x)}(x,y)'
                          for x in generators})
        presentation = interpret(raw, 'U(x)', relations, quotient='Eq(x,y)')
    return CayleyAutomaticGroup(generators, raw, presentation, inverses,
                                identity, codec, name)


# ----------------------------------------------------------------------
# Free groups
# ----------------------------------------------------------------------

_PAD = '*'


def free_group(n: int = 2) -> CayleyAutomaticGroup:
    """The free group Fₙ, an automatic group in Thurston's sense: the language
    is the set of freely reduced words over ``a, b, …`` and their inverses
    ``A, B, …`` (``A = a⁻¹``), the map ``ν`` is injective, and ``E_x`` pairs
    ``w`` with ``wx`` — either ``w`` followed by one extra letter or ``w``
    without its last letter ``x⁻¹`` — so the multipliers are synchronous
    (Epstein et al. 1992, Ch. 2, the standard example; the automata here are
    built directly from that description).

    :param n: the rank, 1 ≤ n ≤ 13 (letters ``a``…``m``).
    """
    if not 1 <= n <= 13:
        raise ValueError("the rank must be between 1 and 13")
    gens = [chr(ord('a') + i) for i in range(n)]
    inv = {g: g.upper() for g in gens}
    letters = gens + [inv[g] for g in gens]
    opposite = {**inv, **{v: k for k, v in inv.items()}}
    alphabet = set(letters) | {_PAD}

    table = {'': {(c,): c for c in letters}}
    for c in letters:
        table[c] = {(d,): d for d in letters if d != opposite[c]}
    language = partial_dfa(alphabet, 1, table, initial='',
                           final=set(table))

    # E_x: w ↦ wx (append x) or wx⁻¹ ↦ w (drop a final x⁻¹); the pairs whose
    # second word is not reduced are removed by the intersection with R²
    multipliers = {}
    for x in letters:
        moves = {'w': {(c, c): 'w' for c in letters}, 'done': {}}
        moves['w'][(_PAD, x)] = 'done'
        moves['w'][(opposite[x], _PAD)] = 'done'
        multipliers[x] = partial_dfa(alphabet, 2, moves, initial='w',
                                     final={'done'})

    def encode(word: Iterable[str]) -> list:
        return list(word)

    def decode(word) -> str:
        return ''.join(s for s in word if s != _PAD)

    return cayley_automatic_group(
        gens + [inv[g] for g in gens], language, None, multipliers,
        inverses={**inv, **{v: k for k, v in inv.items()}}, identity=[],
        codec=FunctionCodec(encode, decode), name=f'free group F{n}')


# ----------------------------------------------------------------------
# Free abelian groups
# ----------------------------------------------------------------------

def free_abelian_group(n: int = 2) -> CayleyAutomaticGroup:
    """The free abelian group ℤⁿ, with generators ``a, b, …`` and inverses
    ``A, B, …``.

    Normal form (new here, not taken from a source): the element
    ``(i₁, …, iₙ)`` is the word whose column ``t`` is a letter in ``{0,+,-}ⁿ``,
    entry ``k`` being the sign of ``i_k`` if ``t < |i_k|`` and ``0`` otherwise
    (so the word has length ``max |i_k|``). A multiplier changes one entry of
    one column, which is synchronous; the sign-block structure of the more
    obvious normal form ``a^i b^j`` is avoided. The map ``ν`` is injective.
    The language automaton has 3ⁿ letters and up to 3ⁿ states, so the rank is
    capped at 5 (about 4 s and 0.4 GB to build; rank 6 would not be
    practical).

    :param n: the rank, 1 ≤ n ≤ 5 (generators ``a``…``e``).
    """
    if not 1 <= n <= 5:
        raise ValueError("the rank must be between 1 and 5")
    from itertools import product
    gens = [chr(ord('a') + i) for i in range(n)]
    inv = {g: g.upper() for g in gens}
    cols = [''.join(c) for c in product('0+-', repeat=n)]
    alphabet = set(cols) | {_PAD}

    # language: per coordinate a sign block followed by zeros, no zero column
    # coordinate states: P (+ so far), M (- so far), Z (zero from here on)
    zero_col = '0' * n
    sign_of = {'+': 'P', '-': 'M', '0': 'Z'}

    def step(states, col):
        out = []
        for st, ch in zip(states, col):
            if st == 'Z':
                if ch != '0':
                    return None
                out.append('Z')
            elif st == 'P':
                if ch == '-':
                    return None
                out.append('P' if ch == '+' else 'Z')
            elif st == 'M':
                if ch == '+':
                    return None
                out.append('M' if ch == '-' else 'Z')
            else:                                     # 'U': the first column
                out.append(sign_of[ch])
        return tuple(out)

    start = ('U',) * n
    seen, queue = {start}, deque([start])
    table = {}
    while queue:
        s = queue.popleft()
        row = {}
        for col in cols:
            if col == zero_col:
                continue
            t = step(s, col)
            if t is not None:
                row[(col,)] = t
                if t not in seen:
                    seen.add(t)
                    queue.append(t)
        table[s] = row
    language = partial_dfa(alphabet, 1, table, initial=start,
                           final=set(table))

    def multiplier(k: int, sign: str) -> SparseDFA:
        other = '-' if sign == '+' else '+'
        unit = '0' * k + sign + '0' * (n - k - 1)       # only entry k = sign
        unit_o = '0' * k + other + '0' * (n - k - 1)

        def with_entry(col, value):
            return col[:k] + value + col[k + 1:]

        pre = {(c, c): 'pre' for c in cols}
        for c in cols:
            if c[k] == '0':
                pre[(c, with_entry(c, sign))] = 'post'     # i_k -> i_k ± 1
            if c[k] == other:
                pre[(c, with_entry(c, '0'))] = 'post'      # shrink a block
        pre[(_PAD, unit)] = 'post'                         # grow the word
        pre[(unit_o, _PAD)] = 'post'                       # shrink the word
        post = {(c, c): 'post' for c in cols}
        return partial_dfa(alphabet, 2, {'pre': pre, 'post': post},
                           initial='pre', final={'post'})

    multipliers = {}
    for k, g in enumerate(gens):
        multipliers[g] = multiplier(k, '+')
        multipliers[inv[g]] = multiplier(k, '-')

    def encode(point: Sequence[int]) -> list:
        point = tuple(point)
        if len(point) != n:
            raise ValueError(f"expected a {n}-tuple, got {point!r}")
        length = max((abs(i) for i in point), default=0)
        return [''.join(('+' if i > 0 else '-') if t < abs(i) else '0'
                        for i in point) for t in range(length)]

    def decode(word) -> Tuple[int, ...]:
        word = [c for c in word if c != _PAD]
        return tuple(sum({'+': 1, '-': -1, '0': 0}[c[k]] for c in word)
                     for k in range(n))

    return cayley_automatic_group(
        gens + [inv[g] for g in gens], language, None, multipliers,
        inverses={**inv, **{v: k for k, v in inv.items()}}, identity=[],
        codec=FunctionCodec(encode, decode), name=f'free abelian group Z^{n}')


# ----------------------------------------------------------------------
# The lamplighter group
# ----------------------------------------------------------------------

def _lamp(br: int, bl: int, cursor: str) -> str:
    return f'{br}{bl}{cursor}'


def lamplighter_group() -> CayleyAutomaticGroup:
    """The lamplighter group ℤ₂≀ℤ = (⊕_ℤ ℤ₂) ⋊ ℤ with generators ``a``
    (toggle the lamp under the lamplighter, an involution), ``t`` (step right)
    and ``T = t⁻¹`` (step left).

    An element is a pair ``(f, p)``: the finite set ``f ⊂ ℤ`` of lit lamps and
    the position ``p``; right multiplication is ``(f, p)·a = (f Δ {p}, p)`` and
    ``(f, p)·t^{±1} = (f, p ± 1)``. KKM Thm 10.6 says such wreath products are
    graph automatic; the *encoding* below is this module's own (not taken from
    the paper) and is validated against the group law in the tests.

    The word of ``(f, p)`` has columns ``0 … m`` with ``m = max(|p|, max |f|)``.
    Column ``j`` is a letter ``βρ λ c``: ``β`` the lamp at ``j``, ``λ`` the lamp
    at ``-j`` (always 0 in column 0) and ``c ∈ {N, R, L}`` marking the
    lamplighter (``R``: at ``j ≥ 0``, ``L``: at ``-j``, ``N``: elsewhere). Folding
    the two half-lines onto one tape is what makes moving the lamplighter by
    one step a change of at most two adjacent columns, hence synchronous; the
    last column is non-trivial, so ``ν`` is injective.

    Elements for the codec are pairs ``(lit, p)`` with ``lit`` an iterable of
    integers.
    """
    letters = [_lamp(br, bl, c) for br in (0, 1) for bl in (0, 1)
               for c in 'NRL']
    alphabet = set(letters) | {_PAD}

    # Language: exactly one cursor, column 0 has no left lamp and no 'L', the
    # last column is not trivial. A state after column 0 is
    # "<cursor seen: s/u><last column trivial: t/n>".
    def name(seen: bool, trivial: bool) -> str:
        return ('s' if seen else 'u') + ('t' if trivial else 'n')

    table = {'start': {}}
    for br in (0, 1):
        for c in 'NR':
            table['start'][(_lamp(br, 0, c),)] = name(c == 'R',
                                                      br == 0 and c == 'N')
    for seen in (False, True):
        for trivial in (False, True):
            row = {}
            for br in (0, 1):
                for bl in (0, 1):
                    for c in 'NRL':
                        if c != 'N' and seen:
                            continue
                        row[(_lamp(br, bl, c),)] = name(
                            seen or c != 'N', br == 0 and bl == 0 and c == 'N')
            table[name(seen, trivial)] = row
    language = partial_dfa(alphabet, 1, table, initial='start',
                           final={name(True, False)})

    # Multipliers. Moving the lamplighter changes only the cursor flags, in
    # two adjacent columns j, j+1 (lamps are unchanged). With p the old and
    # q = p ± 1 the new position, (u-flag, v-flag) of the two columns are
    #   t, p ≥ 0:  j: (R,N)         j+1: (N,R)
    #   t, p < 0:  j: (N, R if j = 0 else L)   j+1: (L,N)
    #   T, p > 0:  j: (N,R)         j+1: (R,N)
    #   T, p ≤ 0:  j: (R if j = 0 else L, N)   j+1: (N,L)
    # At the end of the word, a new column (*, 00R / 00L) appears or an empty
    # last column (00L, *) / (00R, *) disappears.
    def move(direction: int) -> SparseDFA:
        free = [x[:2] for x in letters if x[2] == 'N']
        rows = {'p0': {}, 'p': {}, 'q': {}, 'w1': {}, 'w2': {}, 'end': {}}
        for z in free:
            N = z + 'N'
            rows['p0'][(N, N)] = rows['p'][(N, N)] = 'p'
            rows['q'][(N, N)] = 'q'
            if direction == 1:
                rows['p0'][(z + 'R', N)] = rows['p'][(z + 'R', N)] = 'w1'
                rows['w1'][(N, z + 'R')] = 'q'
                rows['p0'][(N, z + 'R')] = 'w2'
                rows['p'][(N, z + 'L')] = 'w2'
                rows['w2'][(z + 'L', N)] = 'q'
            else:
                rows['p0'][(N, z + 'R')] = rows['p'][(N, z + 'R')] = 'w1'
                rows['w1'][(z + 'R', N)] = 'q'
                rows['p0'][(z + 'R', N)] = 'w2'
                rows['p'][(z + 'L', N)] = 'w2'
                rows['w2'][(N, z + 'L')] = 'q'
        if direction == 1:
            rows['w1'][(_PAD, '00R')] = 'end'
            rows['w2'][('00L', _PAD)] = 'end'
        else:
            rows['w1'][('00R', _PAD)] = 'end'
            rows['w2'][(_PAD, '00L')] = 'end'
        return partial_dfa(alphabet, 2, rows, initial='p0',
                           final={'q', 'end'})

    toggle = {'s': {}, 'post': {}}
    for x in letters:
        if x[2] == 'N':
            toggle['s'][(x, x)] = 's'
            toggle['post'][(x, x)] = 'post'
        else:
            side = 0 if x[2] == 'R' else 1
            flipped = list(x)
            flipped[side] = '1' if x[side] == '0' else '0'
            toggle['s'][(x, ''.join(flipped))] = 'post'
    multipliers = {'a': partial_dfa(alphabet, 2, toggle, initial='s',
                                    final={'post'}),
                   't': move(1), 'T': move(-1)}

    def encode(element) -> list:
        lit, p = element
        lit = set(lit)
        m = max([abs(p)] + [abs(i) for i in lit])
        word = []
        for j in range(m + 1):
            cursor = 'N' if j != abs(p) else ('R' if p >= 0 else 'L')
            word.append(_lamp(int(j in lit), int(j > 0 and -j in lit), cursor))
        return word

    def decode(word):
        word = [c for c in word if c != _PAD]
        lit, p = set(), 0
        for j, c in enumerate(word):
            if c[0] == '1':
                lit.add(j)
            if c[1] == '1':
                lit.add(-j)
            if c[2] == 'R':
                p = j
            elif c[2] == 'L':
                p = -j
        return frozenset(lit), p

    return cayley_automatic_group(
        ['a', 't', 'T'], language, None, multipliers,
        inverses={'a': 'a', 't': 'T', 'T': 't'},
        identity=[_lamp(0, 0, 'R')], codec=FunctionCodec(encode, decode),
        name='lamplighter group Z2 wr Z')


# ----------------------------------------------------------------------
# The Heisenberg group
# ----------------------------------------------------------------------

def _twos_length(v: int) -> int:
    """Number of bits of the shortest two's-complement form of `v`."""
    return (v if v >= 0 else -v - 1).bit_length() + 1


def heisenberg_group(_spec_override: Optional[dict] = None
                     ) -> CayleyAutomaticGroup:
    """The Heisenberg group H₃(ℤ) of upper unitriangular integer matrices
    ``[[1,a,c],[0,1,b],[0,0,1]]``, written ``(a, b, c)``, with the product
    ``(a,b,c)(a',b',c') = (a+a', b+b', c+c'+a·b')``. Generators ``x, y, z`` are
    ``(1,0,0), (0,1,0), (0,0,1)`` and ``X, Y, Z`` their inverses; right
    multiplication is ``x: a+1``, ``y: b+1, c+a``, ``z: c+1``.

    KKM 2014 (arXiv:1107.3645) Example 6.6 states that H₃(ℤ) is graph automatic
    (words ``⊗(a,b,c)`` in binary, matrices ``[[1,a,b],[0,1,c],[0,0,1]]``, so
    the paper's ``(a,b,c)`` is this code's ``(a,c,b)``; its generators A, B, C
    are this code's ``x, z, y``). The paper's multiplier language for C is
    ``(a,b,c) → (a,b,1+c)``; this omits the corner update (``X·C`` has corner
    ``b+a``), so it is not the right multiplication and is not used here. The
    automata here are this module's own, derived from the matrix law and
    checked against it in the tests. Sect. 7 of the paper says H₃(ℤ) is not
    automatic (cited, not proved here). Note that ``y`` also changes the
    corner entry ``c`` by ``a``.

    Encoding: the word of ``(a, b, c)`` has ``L`` columns, ``L`` the least
    length such that all three coordinates fit in ``L``-bit two's complement
    (``-2^{L-1} ≤ v < 2^{L-1}``); column ``i`` is the string of bit ``i``
    (least significant first) of ``a``, ``b``, ``c``, e.g. ``'101'``. The word
    is in the language iff it is non-empty and, if ``L > 1``, its last two
    columns differ (minimality); ``ν`` is injective, zero is ``['000']``. A
    multiplier is a carry automaton reading ``u`` and ``v`` in parallel, where
    the padding of the shorter word stands for its sign extension; it also
    checks one extra sign-extended column so that overflow is not mistaken
    for a wrap-around. The length changes by at most one.

    Elements for the codec are triples of integers.

    ``_spec_override`` is a test hook: it replaces the update lists of some
    generators (e.g. to build a deliberately wrong multiplier); leave it unset.
    """
    from itertools import product
    cols = [''.join(c) for c in product('01', repeat=3)]
    alphabet = set(cols) | {_PAD}

    # language: state (previous column, ok); ok = single column or last two differ
    table = {'start': {(c,): (c, True) for c in cols}}
    for c in cols:
        for ok in (True, False):
            table[(c, ok)] = {(d,): (d, d != c) for d in cols}
    language = partial_dfa(alphabet, 1, table, initial='start',
                           final={(c, True) for c in cols})

    # generator g: list of (target coordinate, source) with source a constant
    # +1/-1 or a coordinate index (add / subtract that coordinate)
    spec = {'x': [(0, 1)], 'X': [(0, -1)],
            'y': [(1, 1), (2, ('a', 1))], 'Y': [(1, -1), (2, ('a', -1))],
            'z': [(2, 1)], 'Z': [(2, -1)]}
    spec.update(_spec_override or {})

    def column_step(changes, carries, cu, cv):
        """One bit position of ``v = u + w``: the new carries, or None."""
        targets = {t for t, _ in changes}
        for k in range(3):
            if k not in targets and cu[k] != cv[k]:
                return None
        new = []
        for (t, src), carry in zip(changes, carries):
            ub, vb = int(cu[t]), int(cv[t])
            if src == 1:
                w = 0                       # +1: carry-in 1, w = 0...0
            elif src == -1:
                w = 1                       # -1: w = 1...1, carry-in 0
            else:
                w = int(cu[0]) ^ (src[1] == -1)    # ±a: a, or ~a with carry-in 1
            if (ub ^ w ^ carry) != vb:
                return None
            new.append(1 if ub + w + carry >= 2 else 0)
        return tuple(new)

    def multiplier(g: str) -> SparseDFA:
        changes = spec[g]
        cin = tuple(1 if (s == 1 or (s != -1 and s[1] == -1)) else 0
                    for _, s in changes)
        # state: (carries, last u column, last v column, which word ended)
        init = (cin, None, None, 0)
        rows, seen, queue = {}, {init}, deque([init])
        accepting = set()
        while queue:
            state = queue.popleft()
            carries, lu, lv, ended = state
            row = {}
            if lu is not None:
                # the extra sign-extended column, then done
                if column_step(changes, carries, lu, lv) is not None:
                    accepting.add(state)
            for cu in cols + [_PAD]:
                for cv in cols + [_PAD]:
                    if cu == _PAD and (cv == _PAD or lu is None):
                        continue
                    if cv == _PAD and lv is None:
                        continue
                    if (ended == 1 and cu != _PAD) or (ended == 2 and cv != _PAD):
                        continue
                    eu = lu if cu == _PAD else cu
                    ev = lv if cv == _PAD else cv
                    nxt = column_step(changes, carries, eu, ev)
                    if nxt is None:
                        continue
                    t = (nxt, eu, ev, 1 if cu == _PAD else 2 if cv == _PAD
                         else ended)
                    row[(cu, cv)] = t
                    if t not in seen:
                        seen.add(t)
                        queue.append(t)
            rows[state] = row
        return partial_dfa(alphabet, 2, rows, initial=init, final=accepting)

    multipliers = {g: multiplier(g) for g in spec}

    def encode(element: Sequence[int]) -> list:
        triple = tuple(element)
        if len(triple) != 3 or not all(
                isinstance(v, int) and not isinstance(v, bool) for v in triple):
            raise ValueError(f"expected a triple of integers, got {element!r}")
        length = max(_twos_length(v) for v in triple)
        return [''.join(str(v >> i & 1) for v in triple)
                for i in range(length)]

    def decode(word) -> Tuple[int, int, int]:
        word = [c for c in word if c != _PAD]
        out = []
        for k in range(3):
            v = sum(int(c[k]) << i for i, c in enumerate(word))
            if word and word[-1][k] == '1':
                v -= 1 << len(word)
            out.append(v)
        return tuple(out)

    return cayley_automatic_group(
        list(spec), language, None, multipliers,
        inverses={'x': 'X', 'X': 'x', 'y': 'Y', 'Y': 'y', 'z': 'Z', 'Z': 'z'},
        identity=['000'], codec=FunctionCodec(encode, decode),
        name='Heisenberg group H3(Z)')
