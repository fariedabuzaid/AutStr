"""Counting toolkit for finite class-2 group members.

Standard invariants of computational group theory -- group order, number of
conjugacy classes, commuting probability, centralizer, centre and class sizes,
order statistics and the number of solutions of group-word equations -- on the
finite members of the class-2 group classes `CutRankGroups` (words),
`CutRankTreeGroups` and `CocycleRankWidthGroups` (trees). Everything runs on
`evaluate_implicit`: the exact run-counting DP of `autstr.implicit` over the
member's advice, so no automaton is compiled and members whose automata cannot
be built (chain-ring members) are covered.

Source: F. Abu Zaid, *Taming the Wild Stratum: Class-2 Groups of Bounded
Rank-Width* (preprint,
https://fariedabuzaid.github.io/uploads/taming-wild-stratum-rank-width.pdf),
section "The decomposition as a data structure". Proposition "counting
solutions": for a quantifier-free formula psi in {M, eq} the number of
solutions is computed by a run-counting DP with O(``|advice|``) arithmetic
operations and no subset construction. Corollary "conjugacy classes"
(Burnside): the number of commuting pairs is k(G) * ``|G|``, counted as
#{(x,y,z) : M(x,y,z) and M(y,x,z)} and divided by ``|G|``, which is
:math:`p^{d(|X|+|Z|)}`.
The paragraph after the corollary: the same argument counts every
quantifier-free system whose auxiliaries are uniquely determined (example:
x^m = 1, with the identity as the unique e with M(e,e,e)); these counts are
numbers, not first-order properties. `count_equation_solutions` rests on that
remark. The running example of the paper (d = 1, k(G) = 2p^3 - p) is a test and
a benchmark case.

Cost. The O(``|advice|``) bound holds for fixed p, d, r and a given advice, and only
for quantifier-free formulas: `group_order`, `conjugacy_class_count`,
`commuting_probability`, `centralizer_size`, `conjugacy_class_size`,
`order_statistics`, `exponent` and `count_equation_solutions` are
quantifier-free (the auxiliary variables of an equation are free, not bound).
The constant grows exponentially with the number of variables, because the DP
guesses all tuples of digits per position: a power x^m uses about log2(m)
auxiliaries. Measured in the development sandbox (p = 3, extraspecial of order
3^5): k(G) 0.1 s, ``[x,y] = 1`` 0.8 s, ``[x,y] = z`` 7 s, and ``[x,y] = z``
together with ``x^3 = 1`` 170 s (50 s on order 27); keep systems to about
five variables. `count_equation_solutions` (hence `order_statistics` and
`exponent`) raise a `ValueError` before the DP when q^(element tapes)
exceeds 3^6 = 729, where q = p^d is the size of the digit ring Z/q (q = p for
d = 1); for width r >= 2 the estimate is q^tapes * q^r, because the width
enlarges the automaton state (deficit, w in Z_p^r), not the alphabet (one
digit of Z/q per element and tape). The factor was calibrated on width-2
members: Z/4 ``x*y = y*x`` (3 tapes, estimate 1024) ran out of 5 GB, while Z/2
``[x,y] = z`` (5 tapes), Z/3 ``[x,y] = 1`` and ``x^9 = 1`` (4 tapes) finish in
seconds (estimates 128, 729). The same guard covers
`conjugacy_class_count` and `commuting_probability` (three tapes),
`centralizer_size` (two) and `center_size` (three: x, y, z), so for instance
k(G) is refused for q = 16 (16^3 = 4096). This is a heuristic, not a sharp limit: 729 is the
largest alphabet measured to finish quickly (p = 3, six open tapes: 170 s; p = 2,
eight tapes: 72 s), some larger systems finish in minutes with several GB
(``[x,y] = 1`` at p = 7: 141 s, 3.9 GB). Beyond it the DP ran out of memory at
5 GB: Z/8 members with x^16 = 1 or ``[x,y] = 1`` (4096), p = 7 with x^7 = 1
(four tapes, 2401), p = 3 with three equations on seven tapes (2187), p = 2
with x^63 = 1 (ten tapes, 1024). So `order_statistics` and `exponent` work only
while the exponent chain fits (for p = 7 not at all: x^7 needs four tapes).
The cocycle class pays a much larger constant: its advice has long instruction
stretches and the composite state holds about 20 register vectors. Measured on
the paper's running example (d = 1, ``|G|`` = p^5, k = 2p^3 - p): k(G) takes
1.7 s for p = 2 (257 reachable composite states per node at most) and 150 s for
p = 3 (6562 states per node), against 0.1 s for the extraspecial word member at
p = 3. Brute force over the :math:`|G|^2` pairs needs under a second for both,
and the class-2 commutator-rank algorithm milliseconds (see the benchmark), so
the DP pays off only where enumeration of :math:`|G|^2` pairs is out of reach. States
that can no longer accept (a dead component of a conjunction) are merged into
one, which cut the p = 2 time from 20 s to 1.7 s. `center_size` uses a
quantified formula (``all y. all z. ...``), counted exactly through the
on-the-fly subset construction, without the paper's linear bound;
quantifier-free alternatives (the commutator map, or power sums
:math:`\\sum_g |C(g)|^j`) are not implemented.
Finding a layout (the advice) for a given group is a separate problem.

Conventions. Words are written over lower-case variable names with ``*``
(product), ``^k`` (power with a fixed integer literal, negative allowed, so
``x^-1`` is the inverse; a chained ``x^2^3`` is rejected, write ``(x^2)^3``),
``1`` (the identity), parentheses and the commutator
``[a,b] = a^-1 * b^-1 * a * b``. In a class-2 group the other convention
``a * b * a^-1 * b^-1`` gives the same element.
"""
import itertools
import numbers
import re
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple, Union

from autstr.cocycle_groups import CocycleRankWidthGroups
from autstr.groups import CutRankGroups
from autstr.tree_groups import CutRankTreeGroups

# nltk individual variables: one letter other than 'e' (event variables) and
# 'a'.. 'z' lower case, then digits; longer names are not elementary variables
_NAME = re.compile(r'[a-df-z]\d*\Z')
#: largest p^(open tapes) of an equation system that was measured to finish
MAX_ALPHABET = 3 ** 6
_TOKEN = re.compile(r'\s*(?:(-?\d+)|([A-Za-z_][A-Za-z0-9_]*)|(.))')


# ---------------------------------------------------------------- parsing

def _tokens(text: str) -> List[Tuple[str, str]]:
    out, pos = [], 0
    text = text.strip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if m is None:
            break
        num, name, ch = m.groups()
        if num is not None:
            out.append(('int', num))
        elif name is not None:
            out.append(('name', name))
        else:
            out.append(('op', ch))
        pos = m.end()
    return out


class _Parser:
    """word := term ('*' term)*;  term := atom ('^' INT)?;
    atom := NAME, '1', '(' word ')' or '[' word ',' word ']'."""

    def __init__(self, text: str):
        self.text = text
        self.toks = _tokens(text)
        self.i = 0

    def fail(self, msg):
        raise ValueError(f"cannot parse {self.text!r}: {msg}")

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else (None, None)

    def take(self, kind=None, val=None):
        tok = self.peek()
        if tok[0] is None or (kind and tok[0] != kind) \
                or (val is not None and tok[1] != val):
            self.fail(f"expected {val or kind}, found {tok[1]!r}")
        self.i += 1
        return tok

    def parse(self):
        node = self.word()
        if self.i != len(self.toks):
            if self.peek() == ('op', '/'):
                self.fail("division is not supported (write x*y^-1)")
            self.fail(f"unexpected {self.peek()[1]!r}")
        return node

    def word(self):
        node = self.term()
        while self.peek() == ('op', '*'):
            self.i += 1
            node = ('mul', node, self.term())
        return node

    def term(self):
        node = self.atom()
        if self.peek() == ('op', '^'):
            self.i += 1
            kind, val = self.peek()
            if kind == 'int':
                self.i += 1
                node = ('pow', node, int(val))
            elif kind == 'name':
                raise ValueError(
                    f"cannot parse {self.text!r}: the exponent {val!r} is "
                    "symbolic; exponents must be integer literals (write "
                    "f'x^{p}' for a fixed p)")
            else:
                self.fail("an integer exponent must follow '^'")
            if self.peek() == ('op', '^'):
                self.fail("chained exponents are ambiguous; write (x^2)^3 "
                          "or x^8")
        return node

    def atom(self):
        kind, val = self.peek()
        if kind == 'int':
            if val != '1':
                self.fail(f"the only constant is the identity 1, found {val}")
            self.i += 1
            return ('one',)
        if kind == 'name':
            self.i += 1
            if not _NAME.match(val):
                self.fail(f"{val!r} is not a variable name (one lower-case "
                          "letter other than 'e', then optional digits)")
            return ('var', val)
        if (kind, val) == ('op', '('):
            self.i += 1
            node = self.word()
            self.take('op', ')')
            return node
        if (kind, val) == ('op', '['):
            self.i += 1
            a = self.word()
            self.take('op', ',')
            b = self.word()
            self.take('op', ']')
            return ('comm', a, b)
        if (kind, val) == ('op', '/'):
            self.fail("division is not supported (write x*y^-1)")
        self.fail(f"unexpected {val!r}")


def _variables(node, out: set):
    if node[0] == 'var':
        out.add(node[1])
    elif node[0] in ('mul', 'comm'):
        _variables(node[1], out)
        _variables(node[2], out)
    elif node[0] == 'pow':
        _variables(node[1], out)
    return out


# ------------------------------------------------------------ translation

class _Translator:
    """Translates words into a conjunction of M and Eq atoms.

    Every auxiliary variable is introduced as the value of a product, an
    inverse or the identity, hence is a function of the original variables, so
    the number of satisfying tuples over originals plus auxiliaries equals the
    number over the originals alone:
      * ``M(a,b,c)``      c = a*b            (unique given a, b);
      * ``M(a,i,e)``      i = a^-1           (unique given a and e);
      * ``M(e,e,e)``      e = 1              (the only idempotent of a group).
    Powers are square-and-multiply chains of products, commutators products of
    inverses; both only compose the cases above."""

    def __init__(self, taken, fixed_identity: bool = False):
        self.taken = set(taken)
        self.atoms: List[str] = []
        self.cache: Dict[tuple, str] = {}
        self.e: Optional[str] = None
        # with `fixed_identity` the name `e` is meant to be assigned the
        # identity element by the caller (a fixed tape costs nothing in the
        # DP, a defined one adds a variable); `e_used` tells whether it occurs
        self.fixed_identity = fixed_identity
        self.e_used = False
        if fixed_identity:
            self.e = self.fresh()

    def fresh(self) -> str:
        # not `SymbolicContext.fresh_name`: its `_v<i>` names are no nltk
        # individual variables, so the string formula layer would drop them
        for i in itertools.count():
            name = f"t{i}"
            if name not in self.taken:
                self.taken.add(name)
                return name

    def emit(self, atom: str):
        if atom not in self.atoms:
            self.atoms.append(atom)

    def one(self, target=None) -> str:
        if self.fixed_identity:
            self.e_used = True
            return self.copy(self.e, target)
        if target is not None and self.e is None:
            self.e = target                       # target becomes the identity
        elif self.e is None:
            self.e = self.fresh()
        self.emit(f"M({self.e},{self.e},{self.e})")
        if target is not None and target != self.e:
            self.emit(f"Eq({self.e},{target})")
        return self.e

    def mul(self, a, b, target=None) -> str:
        key = ('mul', a, b)
        if target is None and key in self.cache:
            return self.cache[key]
        out = target or self.fresh()
        self.emit(f"M({a},{b},{out})")
        self.cache.setdefault(key, out)
        return out

    def inv(self, a, target=None) -> str:
        key = ('inv', a)
        if target is None and key in self.cache:
            return self.cache[key]
        e = self.one()
        out = target or self.fresh()
        self.emit(f"M({a},{out},{e})")
        self.cache.setdefault(key, out)
        return out

    def power(self, a, k, target=None) -> str:
        if k == 0:
            return self.one(target)
        if k < 0:
            return self.inv(self.power(a, -k), target)
        if k == 1:
            return self.copy(a, target)
        bits = bin(k)[3:]                         # after the leading 1
        r = a
        for i, bit in enumerate(bits):
            last = i == len(bits) - 1
            if bit == '1':
                r = self.mul(r, r)
                r = self.mul(r, a, target if last else None)
            else:
                r = self.mul(r, r, target if last else None)
        return r

    def copy(self, a, target):
        if target is None:
            return a
        self.emit(f"Eq({a},{target})")
        return target

    def build(self, node, target=None) -> str:
        kind = node[0]
        if kind == 'var':
            return self.copy(node[1], target)
        if kind == 'one':
            return self.one(target)
        if kind == 'mul':
            return self.mul(self.build(node[1]), self.build(node[2]), target)
        if kind == 'pow':
            return self.power(self.build(node[1]), node[2], target)
        # c = [a,b] = a^-1 b^-1 a b  <=>  b*a*c = a*b: the two products are
        # determined by a, b and c by left cancellation -- two auxiliaries
        # and no identity or inverses
        a, b = self.build(node[1]), self.build(node[2])
        ab, ba = self.mul(a, b), self.mul(b, a)
        out = target or self.fresh()
        self.emit(f"M({ba},{out},{ab})")
        return out

    def equation(self, lhs, rhs):
        if lhs[0] == 'var':
            self.build(rhs, target=lhs[1])
        elif rhs[0] == 'var':
            self.build(lhs, target=rhs[1])
        elif rhs[0] == 'one':
            self.build(lhs, target=self.one())    # w = 1: w's last product is e
        else:
            self.build(rhs, target=self.build(lhs))


def _translate(equations, taken=(), fixed_identity: bool = False):
    if isinstance(equations, str):
        equations = [equations]
    if not isinstance(equations, (list, tuple)):
        raise ValueError("equations must be a string or a list of strings")
    equations = list(equations)
    if not equations or not all(isinstance(e, str) for e in equations):
        raise ValueError("equations must be a non-empty list of strings")
    parsed, names = [], set()
    for text in equations:
        if text.count('=') != 1:
            raise ValueError(f"{text!r}: an equation needs exactly one '='")
        left, right = text.split('=')
        sides = (_Parser(left).parse(), _Parser(right).parse())
        parsed.append(sides)
        for s in sides:
            _variables(s, names)
    tr = _Translator(set(names) | set(taken), fixed_identity)
    for lhs, rhs in parsed:
        tr.equation(lhs, rhs)
    for name in sorted(names):                    # e.g. x in "x^0 = 1"
        if not any(name in re.findall(r'\w+', atom) for atom in tr.atoms):
            tr.emit(f"Eq({name},{name})")
    aux = sorted(tr.taken - set(names) - set(taken)
                 - ({tr.e} if fixed_identity else set()))
    return tr, " and ".join(f"({a})" for a in tr.atoms), sorted(names), aux


def _check_element(name, g):
    """An element is a pair ``(b, a)`` of sequences of ints (not bool, not
    float): the classes' `encode` only range-checks, so ``True`` and ``1.0``
    would pass it and match nothing."""
    ok = (isinstance(g, (tuple, list)) and len(g) == 2
          and all(isinstance(part, (tuple, list)) for part in g)
          and all(isinstance(v, numbers.Integral)
                  and not isinstance(v, bool) for part in g for v in part))
    if not ok:
        raise ValueError(f"the element for {name!r} must be a pair (b, a) of "
                         f"sequences of integers, got {g!r}")


def translate_equations(equations: Union[str, Sequence[str]],
                        taken=()) -> Tuple[str, List[str], List[str]]:
    """Translate a system of group-word equations into a conjunction of
    ``M``/``Eq`` atoms with uniquely determined auxiliaries.

    :param equations: one string ``"lhs = rhs"`` or a list of them, see the
        module docstring for the word syntax.
    :param taken: names the auxiliaries must avoid (e.g. fixed variables).
    :returns: ``(formula, variables, auxiliaries)``: the formula string, the
        sorted user variables and the auxiliary names (one of them is the
        identity ``M(e,e,e)`` when the equations use ``1`` or inverses).
    :raises ValueError: on syntax errors, symbolic exponents, division or any
        construct that would need a non-unique auxiliary.
    """
    _, formula, names, aux = _translate(equations, taken)
    return formula, names, aux


# --------------------------------------------------------------- counting

class GroupCounter:
    """Counting API over one class of finite class-2 groups.

    :param klass: a `CutRankGroups`, `CutRankTreeGroups` or
        `CocycleRankWidthGroups` instance.
    :param sites: the `CocycleSites` of the member (only for
        `CocycleRankWidthGroups`, whose advice depends on them).

    The ``advice`` arguments are the advice of the member (a word for
    `CutRankGroups`, a tree for the tree classes); elements are the ``(b, a)``
    tuples of the class. All counts are exact Python integers. See the module
    docstring for the cost of each method and the paper's proposition and
    corollary they implement.
    """

    def __init__(self, klass, sites=None):
        if not isinstance(klass, (CutRankGroups, CutRankTreeGroups,
                                  CocycleRankWidthGroups)):
            raise ValueError("klass must be a CutRankGroups, "
                             "CutRankTreeGroups or CocycleRankWidthGroups")
        needs_sites = isinstance(klass, CocycleRankWidthGroups)
        if needs_sites and sites is None:
            raise ValueError("CocycleRankWidthGroups needs the member's "
                             "`sites`")
        if sites is not None and not needs_sites:
            raise ValueError("`sites` only applies to CocycleRankWidthGroups")
        self.klass = klass
        self.sites = sites
        self.p = klass.p

    # -- primitive ------------------------------------------------------

    def _solutions(self, phi: str, advice, fixed: Dict):
        for name in fixed:
            if not isinstance(name, str) or not _NAME.match(name):
                raise ValueError(f"{name!r} is not a variable name")
        for name, g in fixed.items():
            _check_element(name, g)
        if self.sites is not None:
            return self.klass.evaluate_implicit(phi, self.sites, advice,
                                                **fixed)
        return self.klass.evaluate_implicit(phi, advice, **fixed)

    def _check_cost(self, tapes: int):
        """Raise `ValueError` before the DP when `tapes` element tapes (open
        or quantified variables) would need more than `MAX_ALPHABET` letters
        per position: q^tapes, q = p^d the digit ring. A width-r member
        (r >= 2) has the same alphabet but a larger automaton state
        (deficit, w in Z_p^r), so the cost is scaled by q^r there, a rough
        factor calibrated on width-2 members (Z/4: 2 tapes fine, 3 tapes out
        of memory; Z/2 with 5 and Z/3 with 4 tapes finish in seconds)."""
        q = getattr(self.klass, 'q', self.p)
        r = getattr(self.klass, 'r', 1)
        size = q ** tapes * (q ** r if r > 1 else 1)
        if size > MAX_ALPHABET:
            raise ValueError(
                f"{tapes} element variables over Z/{q} (width {r}) need an "
                f"alphabet of q^tapes = {q ** tapes} letters per position "
                f"(cost estimate {size} > {MAX_ALPHABET}), "
                "beyond what the DP can hold in memory; use fewer variables "
                "or smaller exponents")

    def count_satisfying(self, phi: str, advice, **fixed) -> int:
        """The number of assignments of the open free variables of `phi` (an
        nltk formula over ``M``, ``Eq``, e.g. ``'M(x,y,z) and M(y,x,z)'``) on
        the member presented by `advice`; variables given as keyword
        arguments are fixed to those elements. Equal to
        ``klass.evaluate_implicit(...).count()`` (an unrestricted Python int,
        unlike ``len``); linear in the advice for
        quantifier-free `phi`, see the module docstring otherwise."""
        return self._solutions(phi, advice, fixed).count()

    # -- invariants -------------------------------------------------------

    def group_order(self, advice) -> int:
        """``|G|``, the count of ``Eq(x,x)``.

        :raises ValueError: if `advice` presents no group (``|G|`` >= 1
            always)."""
        order = self.count_satisfying('Eq(x,x)', advice)
        if order == 0:
            raise ValueError("not a valid advice: it presents no element")
        return order

    def _commuting_pairs(self, advice) -> int:
        # z = x*y = y*x is unique, so triples are in bijection with pairs
        self._check_cost(3)
        return self.count_satisfying('M(x,y,z) and M(y,x,z)', advice)

    def conjugacy_class_count(self, advice) -> int:
        """k(G) = #{commuting pairs} / ``|G|`` (Burnside; the paper's Corollary
        "conjugacy classes"), quantifier-free."""
        order = self.group_order(advice)
        pairs = self._commuting_pairs(advice)
        k, rem = divmod(pairs, order)
        if rem:                                   # pragma: no cover
            raise ArithmeticError("commuting pairs not divisible by |G|")
        return k

    def commuting_probability(self, advice) -> Fraction:
        """The probability that two uniform elements commute, k(G)/``|G|``."""
        order = self.group_order(advice)
        return Fraction(self._commuting_pairs(advice), order * order)

    def centralizer_size(self, g, advice) -> int:
        """``|C_G(g)|``: the y with g*y = y*g (quantifier-free)."""
        self._check_cost(2)
        size = self.count_satisfying('M(g,y,z) and M(y,g,z)', advice, g=g)
        if size == 0:                 # g itself always commutes with g
            raise ValueError("not a valid advice or element: empty "
                             "centralizer")
        return size

    def conjugacy_class_size(self, g, advice) -> int:
        """``|G| / |C_G(g)|``, the size of the conjugacy class of g."""
        return self.group_order(advice) // self.centralizer_size(g, advice)

    def center_size(self, advice) -> int:
        """``|Z(G)|``, counted from ``all y. all z. (M(x,y,z) -> M(y,x,z))``.
        This has a quantifier, so it runs through the on-the-fly subset
        construction and does not have the paper's linear bound."""
        self.group_order(advice)              # rejects advice without a group
        self._check_cost(3)                   # x, y, z
        return self.count_satisfying(
            'all y.(all z.(M(x,y,z) -> M(y,x,z)))', advice)

    def count_equation_solutions(self, equations: Union[str, Sequence[str]],
                                 advice, **fixed) -> int:
        """The number of assignments of the variables of the equation system
        (those not fixed) on the member, e.g. ``["[x,y] = z", "x^3 = 1"]``.
        Auxiliaries of the translation are uniquely determined (see
        `translate_equations`), so they do not change the count; variables
        that occur in no equation are not counted. `fixed` maps variable names
        to elements. Quantifier-free; each power x^m costs about log2(m)
        auxiliary variables."""
        tr, phi, names, aux = _translate(equations, fixed, fixed_identity=True)
        unknown = set(fixed) - set(names)
        if unknown:
            raise ValueError(f"fixed variables {sorted(unknown)} occur in "
                             "no equation")
        self.group_order(advice)              # rejects advice without a group
        self._check_cost(len(names) - len(fixed) + len(aux))
        if tr.e_used:
            fixed = dict(fixed, **{tr.e: self.identity(advice)})
        return self.count_satisfying(phi, advice, **fixed)

    def identity(self, advice):
        """The identity element of the member, found as the unique solution
        of ``M(u,u,u)`` (the only idempotent of a group)."""
        sol = self._solutions('M(u,u,u)', advice, {}).first()
        if sol is None:
            raise ValueError("not a valid advice: it presents no group")
        return sol['u']

    def order_statistics(self, advice) -> Dict[int, int]:
        """{order: number of elements of that order}. The group is a p-group,
        so the orders are powers of p; the count of ``x^(p^j) = 1`` for
        j = 0, 1, ... (until it reaches ``|G|``) is differenced."""
        order = self.group_order(advice)
        stats, prev, j = {}, 0, 0
        while True:
            n = self.count_equation_solutions(f"x^{self.p ** j} = 1", advice)
            if n > prev:
                stats[self.p ** j] = n - prev
            prev = n
            if n == order:
                return stats
            j += 1

    def exponent(self, advice) -> int:
        """The exponent of G: the largest element order."""
        return max(self.order_statistics(advice))
