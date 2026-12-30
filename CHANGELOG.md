# Changelog

All notable changes to AutStr are recorded here. Versions follow
[semantic versioning](https://semver.org): the major number changes when
existing code has to be edited to keep working.

Each release since v2.0 is also a snapshot of an experiment in AI-assisted
algorithm engineering — see the [README](https://github.com/fariedabuzaid/AutStr#readme) for that story.

---

## Unreleased

**Counting toolkit for finite class-2 groups.** New module `autstr.group_counting` with
`GroupCounter(klass[, sites])` for `CutRankGroups`, `CutRankTreeGroups` and `CocycleRankWidthGroups`
members, all on top of `evaluate_implicit` (nothing is compiled, so ring members with unbuildable
automata work): `count_satisfying`, `group_order`, `conjugacy_class_count` (Burnside, number of commuting
pairs / `|G|`), `commuting_probability`, `centralizer_size`, `conjugacy_class_size`, `center_size`,
`order_statistics`, `exponent` and `count_equation_solutions` for systems of word equations
(`*`, `^k` with integer literals, `1`, commutator `[a,b] = a^-1 b^-1 a b`; auxiliaries are uniquely
determined products, so counts are exact; symbolic exponents and division raise `ValueError`). Quantifier-free
counts are the run-counting DP of F. Abu Zaid, *Taming the Wild Stratum* (preprint), Prop. "counting solutions"
and Cor. "conjugacy classes" (O(`|advice|`) for fixed p, d, r, but exponential in the number of
variables; systems with q^(open variables) > 3^6 (q = p^d, a heuristic limit) raise `ValueError`, e.g. `order_statistics` for p = 7);
`center_size` uses a quantified formula and has no linear bound. Chained exponents `x^2^3` are rejected. Tests against brute force, the extraspecial
closed formulas (k = p^(2m)+p-1) and the ring members Z/8 and width-2 Z/4;
`benchmarks/group_counting_benchmark.py` compares the DP with the class-2 Smith-normal-form algorithm and brute force.
Solution sets of `autstr.implicit` gain `count()` (an exact int, not limited to `sys.maxsize` like `len`) and
`first()` (one solution, found without recursion); `TreeSolutionSet` counting and `CutRankTreeGroups.decode` no longer
recurse over the advice, so advice deeper than the recursion limit works. `ta_product` merges the states of a
conjunction in which an atom declared `dead=` (absorbing rejecting) has died; the cocycle atoms do, which makes
counting on `CocycleRankWidthGroups` about 12 times faster (paper's running example, p = 2: 20 s to 1.7 s).

**Counting and growth of definable relations.** `AutomaticPresentation.count(phi, n_max)`
(and `Formula.count`, `Relation.count`) returns the exact number of satisfying tuples whose longest
component has length exactly n, for n = 0..n_max (the tuple norm is this library's convention, extending
Blumensath's element length, arXiv:2505.22821 §2; his Def. 3.1 counts length ≤ n, the cumulative sum);
the relation is first intersected with the padded domain product (a disjunction's automaton may accept
non-elements and malformed convolutions); `n_max` must be a non-negative `int`.
`growth(phi)` classifies the relation as `'finite'`, `('polynomial', d)` (count by norm O(n^d),
cumulative count Θ(n^(d+1)); the count itself may vanish for periodic languages) or `'exponential'`
(Krieger–Rampersad–Shallit, arXiv:0711.4990 (2007), Thm 5 for the degree, §3.2 after Lemma 8 for the classes). Building blocks in
`utils.automata_tools`: `count_by_length`, `count_tuples_by_norm`, `growth_class`. Quotient
presentations count representatives (domain words), not classes. Word engine, single structures only.
Tests compare with direct enumeration of tuples, brute-force word counts of random DFAs and the
Perron–Frobenius criterion.
Conventions checked against the sources (#99): Blumensath (LMCS 22(1), 2026) defines only the length of
single elements and counts cumulatively (Def. 3.1); he uses ‖ā‖ for tuples (Lemma 5.2) without defining
it, and our max-length norm is the consistent reading; Krieger–Rampersad–Shallit's arXiv:0711.4990 counts words of exactly length m,
order Θ(m^(k-1)) for k cycles on a path, which is our degree d = k − 1 (the later DLT 2008 / IJFCS
version with Gawrychowski was not read). No behaviour changed.

**Batched acceptance for tree automata.** `SparseTreeAutomaton.accepts_batch`
decides many trees (`Tree`, pre-encoded arrays, or one `Tree` per tape) in
one forest evaluation; `run_forest` is the multi-root form of `run`, which is
now its one-root case. Answers equal the per-tree `accepts`; the empty tree is
rejected (`accepts(None)` returned an index error before). The tree-class
benchmark checks the batch against the loop. NumPy only; no JAX path yet.

**Automatic and Cayley-graph-automatic groups.** New module
`autstr.cayley_automatic`: `cayley_automatic_group(generators, language,
equality, multipliers)` takes the data of a graph-automatic structure on a
Cayley graph (a regular language R, the equality automaton, one multiplier
automaton E_x per generator; Kharlampovich–Khoussainov–Miasnikov 2014,
Def. 6.1/6.4; Epstein et al. 1992) and returns a `CayleyAutomaticGroup`:
the Cayley graph as an `AutomaticPresentation` (R modulo equality through the
quotient interpretation), `graph(x)` as `InfiniteGraph`, `word_problem`,
`multiply`/`evaluate_word`, FO questions (`commute`, `is_abelian`,
`order_divides`, `word_is_identity`) and `check_group_axioms`, which decides
that R is non-empty, that Eq is an equivalence, that every E_x is compatible, total, functional,
bijective, and that declared inverses are converses. Built-in groups need no
automata: `free_group(n)`, `free_abelian_group(n)` and `lamplighter_group()`
(ℤ₂≀ℤ; the language is new to this library). Tests check the multipliers
against free reduction, vector addition and the wreath-product law, and that
broken automata fail the axiom checks. BS(1,n) is not included
(no verified automata). Word engine only.

**Heisenberg group.** `heisenberg_group()` in `autstr.cayley_automatic`: H₃(ℤ)
(KKM 2014, Ex. 6.6) with elements `(a,b,c)` in two's-complement binary, one
tape per coordinate, generators `x,y,z` and inverses `X,Y,Z`, codec
`(a,b,c) ↔ word`. The multipliers are carry automata (31 states for `x,z`,
53 for `y`) derived from the matrix law `(a,b,c)(a',b',c') = (a+a', b+b',
c+c'+ab')` — right multiplication by `y` also adds `a` to `c`, which the
relation printed for C (this code's `y`) in Ex. 6.6 (`(a,b,c) → (a,b,1+c)` in the
paper's coordinates, whose corner is `b`) omits — and tested exhaustively against 3×3
matrix multiplication. Word engine only.

**Worklist minimization.** `SparseDFA.minimize` now refines the partition
with Hopcroft's worklist rule (1971; cf. Valmari 2012) instead of Moore
rounds: an inverse index of the diagrams' leaves is built once, and after a
split only the predecessors of the pieces other than the largest are
re-signed. The result is bit-identical (the coarsest stable partition is
unique; states are renumbered by first occurrence); the old routine stays as
`SparseDFA._minimize_moore` for differential tests. On a 1000-state chain
(`length_automaton(1000)`) `apply1` calls drop from 1,005,006 to 4,008
(813 ms to 8.5 ms). New `benchmarks/minimize_benchmark.py`.

**Finite-cofinite Boolean algebras.** New module `autstr.boolean_algebras`:
`FiniteCofiniteAlgebra(k)` presents FC(ℕ)^k, the k-fold power of the algebra
of finite and cofinite subsets of ℕ (the interval Boolean algebra of ω), on
the word engine. A set is the word `c b_0 … b_n` (tail bit `c`, canonical last
bit), so ∪, ∩, \, Δ, complement, ⊆, 0, 1 are pointwise synchronous automata;
powers use `direct_product`. Elements are `FCSet` values; `finite`,
`equivalent` and `has_at_least_classes` express "finitely many atoms below"
and the 2^k classes modulo finite difference, which separates the powers.
New presentation (Khoussainov–Nies–Rubin–Stephan 2007 cited, characterization
not read). Tests check against a pointwise reference model.

**Faster implicit tree evaluation.** `ImplicitTA.step` is now memoised in a
bounded LRU cache (`memo_size` argument, module default
`autstr.implicit.DEFAULT_TA_MEMO_SIZE = 4096` configurations per automaton;
`None`/`0` disables it), so nested subset constructions no longer recompute
the same configuration. Unhashable symbols or states bypass the cache, so
existing user automata keep working. Results are unchanged. On the same
machine `test_check_implicit_ring` drops from 319 s to 16 s (peak 83 MB to
162 MB; an unbounded memo would peak at 861 MB) and
`test_tree_multiplication_and_sentence_z4` from 80 s to 7 s.

---

## v4.1.0 — December 2026

**New ground and a faster `check`.** This release adds the word-to-tree
transfer, so any word presentation can be queried on the tree engine, the
automatic linear orders (ℚ, ω*, ζ) and the modulo-counting quantifier on the
word engine. Sentences with a leading quantifier block are decided by one
emptiness test, and two bugs around deferred relations and tuple letters are
fixed. Existing code keeps working unchanged.

### Added

- **Word-to-tree transfer — `autstr.transfer`**: `to_tree_presentation(p)`
  turns any `AutomaticPresentation` into an isomorphic
  `TreeAutomaticPresentation`, so word presentations (arithmetics, MSO0,
  groups, ...) can be queried on the tree engine and combined with tree-only
  structures. A word is the left-spine chain below a fresh *marker* root, so
  the empty word (the empty set of MSO0, ...) is the single marker node and
  the transfer is total; each automaton is reversal-determinized
  (`from_string_dfa`), the marker costing one state. `MarkedChainCodec` and
  `TransferredPresentation.default_signature()` carry element codecs over.
  `fresh_marker` picks a marker that sorts after the padding symbol, because
  `SparseTreeAutomaton.accepts` pads with the alphabet's first letter.
  (Blumensath–Grädel 2000.)

- **Automatic linear orders — `autstr.orders`**: `RationalOrder` ((ℚ, <) on the
  words `{0,1}*·1` with the lexicographic order, a proper prefix being smaller;
  codec to dyadic `Fraction`s), `OmegaStar` (ω*) and `Zeta` (ζ), with FO checks
  for totality, density and endpoints. (Khoussainov–Minnes, arXiv:0809.3430.)

- **Modulo-counting quantifier ∃^(r,m)** on the word engine:
  `Formula.exmod(variable, r, m)` holds of the tuples for which the witnesses
  of `variable` form a finite set of size ≡ r (mod m); infinite witness sets
  never satisfy it, and `exmod(v, 0, 1)` is "finitely many". Built by a
  counting subset construction (`autstr.utils.automata_tools.exmod_automaton`).
  Tree engine and uniformly automatic classes raise `NotImplementedError`.
  (Khoussainov–Rubin–Stephan 2004; Kuske–Lohrey 2006.)

### Changed

- **Faster `check` on sentences with a leading quantifier block.** On both
  engines, `AutomaticPresentation.check`, `TreeAutomaticPresentation.check`
  and the symbolic `Formula.check()` (single structures) now replace a maximal
  leading block of ∃ (or of ∀, for sentences, via the negated matrix) by one
  emptiness test of the matrix's automaton instead of one projection
  (determinization) per quantifier. Answers are unchanged. New
  `utils.logic.leading_block_query`, `check_updated` on both presentations,
  `Backend.check`; new benchmark `benchmarks/leading_block_check.py`.
  `check_member` and the class layer are untouched.
- **`to_tree_presentation` keeps deferred relations deferred** (#66): a
  relation the source presentation has not built yet is no longer built at
  transfer time. It is registered as deferred on the `TransferredPresentation`
  and converted with `from_string_dfa` when a query first mentions it (or on
  `relation` / `materialize`). Answers are unchanged.
- `from_string_dfa` works on the transition diagrams instead of a dense
  next-state table, takes optional `marker` and `alphabet` arguments, and
  interns only completed pre-images as states; `string_chain` takes a
  `marker`, and `string_chain_word` inverts it. Results without a marker are
  unchanged.
- `docs/landscape.md`: §9 no longer lists the nonexistent `merge_letters` as a P1
  transfer (now a `research` audit entry); the static-invariant/register-normalization
  row is marked *(check)*/`research`; the ∃^∞ row cites Klimmer–Kuske–Pfau
  (arXiv:2611.30944); the modulo-counting row has fuller references.

### Fixed

- `update` and temporary relations (`check_updated`, `evaluate(updates=...)`)
  build the deferred relations their formulas mention, on both engines; before,
  a formula over a still-deferred relation raised `KeyError`.
- Tuple letters are unambiguous (#65): a single-tape element whose letters are
  themselves tuples (`interpret(..., dimension=k)`, `IntegerGrid(k)`) is no
  longer read as several tapes. `utils.misc.Convolution` marks a convolution
  position, `symbol_components` decides by arity, and `to_tree_presentation`
  now works over product alphabets (`fresh_marker` picks a tuple marker).

---

## v4.0.1 — December 2026

**A soundness fix. Please upgrade.** The word engine could answer
first-order questions wrongly; every earlier release since at least v2.0.0
is affected.

### Fixed

- **Universal quantifier on the word engine (wrong answers).** `all y.φ`
  nested under another variable complemented the projection of `¬φ` without
  normalizing trailing padding. Whenever every counterexample `y` had a
  *longer encoding* than the other variables, `all y.φ` held although it is
  false. Examples that came out true: "there is a greatest element" in
  (ℕ, <), (ℤ, <) and the word-automatic ordinals, "there is a least integer",
  and "there is a greatest finite set" in MSO0. Affected are the string API
  (`check`, `evaluate`) and the symbolic API on word-automatic structures,
  for formulas with a universal quantifier inside the scope of another
  variable (typically the ∃…∀ pattern). Sentences of the form ∀x∃y… and
  outermost universal quantifiers were not affected, nor was the tree
  engine. Found by the implementation agent while adding the linear orders
  (#57).
- **`evaluate` with "not all" (crash).** `optimize_query` rewrote `¬∀v.φ`
  by recursing on the unchanged expression, so every `evaluate` — and every
  symbolic query — containing a negated universal quantifier raised
  `RecursionError`, on both engines.

### Added

- `tests/test_quantifier_soundness.py`: the quantifiers checked against
  references that do not share their code path — known facts (endpoints of
  orders) through both APIs and both engines, brute force on random formulas
  with quantifier alternation relativized to elements of different encoding
  lengths, and the identity `∀y.φ ≡ ¬∃y.¬φ` decided by the engine, plus regression tests for both
  fixes. 17 of the 20 tests fail on v4.0.0; the three that pass are the
  tree-engine cases, which were already correct.

---

## v4.0.0 — August 2026

**The symbolic release.** Queries stop being strings, structures start
declaring their own vocabulary, and the package stops pretending some of its
structures are more "built in" than others.

### Added

**A generic first-order layer — `autstr.symbolic`.**
Variables, relation symbols and function symbols that compose with ordinary
Python operators, compiled against either engine and against uniformly
automatic classes:

```python
x, y, z = BuechiArithmeticZ().symbolic().vars('x y z')
phi = (x + y).eq(z) & z.lt(100)
phi.check()                      # satisfiable?
(3, 4, 7) in phi                 # membership
list(phi.drop(z))                # enumerate, smallest first
```

- `Signature` declares which relations are function graphs, which Python
  operator each binds to, and — via an `ElementCodec` — how Python values
  encode as elements. Terms nest (`((x + y) + z).eq(10)`), arities come from
  the automata, and variable names survive into results.
- Quantifiers (`.all`, `.drop`, `.exinf`), Boolean connectives, `is_finite`,
  membership, and lazy enumeration in length-lexicographic order.
- The same expressions compile against a class, where `check_member` and
  `evaluate_member` decide one member — explicitly or implicitly.
- Ready-made signature builders: `operation_signature`, `order_signature`,
  `graph_signature`, `relational_signature`.

**Every structure declares its own vocabulary.**
`symbolic()` now takes no argument on every structure the library ships:
each provides `default_signature`, so operators and a codec are there from the
start. Büchi arithmetic over ℕ and over ℤ and the MSO0 powerset structure
gained theirs in this release; MSO0's is new capability rather than
convenience — union, intersection and difference as `+`, `*`, `-`, with
solutions returned as Python sets.

**First-order interpretations — `autstr.interpretations`.**
`interpret` *computes* the interpreted presentation from a domain formula, a
formula per relation, an optional dimension *k* (elements are *k*-tuples) and
an optional definable equivalence:

- quotients over words take the shortlex-least member of a class as its
  representative;
- quotients over **trees** take the least *description*, since no order on
  trees is well-founded (Kuske & Weidner) — the same idea made to work without
  a well-order;
- `representatives` exposes the chosen representative of each class.

**Infinite graphs — `autstr.infinite_graphs`, `autstr.turing`.**
`InfiniteGraph` is the shared surface (edge relation, symmetry check, codec);
concrete members are `IntegerGrid` (the Cayley graph of ℤⁿ, built as an
asynchronous product), `RegularTree` (T_k with successors and the prefix
order), and `ConfigurationGraph` for a Turing machine — whose first-order
theory is decidable while reachability, being halting, is not.

**Ordinals — `autstr.ordinals`.** The ordinals below ω^ω on the string engine
and below ω^(ω^n) on the tree engine, each *interpreted* in arithmetic rather
than authored: three formulas over Büchi arithmetic, with the
reverse-lexicographic order on Cantor coefficients.

**The countable atomless Boolean algebra — `autstr.tree_algebra`.** The clopen
algebra of Cantor space, with meet, join and complement as terms, and
`is_atomless` as a decided sentence rather than an assertion.

**Level 2 collapsible pushdown graphs — `autstr.collapsible`.**
Stacks of stacks with collapse links, presented by Kartzow's tree encoding:
blocks hang off each other as right children, links are recovered from the
tree's shape rather than stored, and every stack operation is a bounded rewrite
at the end of the last path. MSO over these graphs is undecidable, so the tree
encoding is the only automatic route to them.

**Reachability for those graphs — `autstr.collapsible_reach`.**
`Reach` is a relation of the configuration graph, so a first-order formula may
ask about runs of *any* length — the question a Turing machine's configuration
graph cannot answer. Following Kartzow's decomposition, every run splits into
four stretches and reachability is the first-order formula

    Reach(x,y) = ∃d ∃f ∃g. A(x,d) ∧ B(d,f) ∧ C(f,g) ∧ D(g,y)

over four reflexive relations — no fifth automaton and no fixpoint over trees.
Underneath, `Summaries` computes per-word returns and loops by saturation
(the paper's own effectiveness argument routes through µ-calculus model
checking, which is not needed), and the nondeterministic guesses of Kartzow's
automata are carried on annotation tapes that are projected away — the move
MONA makes. `reach_along` builds the label-constrained `Reach_L` by putting
the label automaton into a product system; ε-contraction is a special case.

**Serialization for the tree engine.** `SparseTreeAutomatonSerializer` and
`TreeAutomaticPresentationSerializer`, with the same method names as the string
side (`automatic_presentation_to_file` / `..._from_file`). A tree automaton's
compiled form is a sorted table of child pairs with one decision-diagram root
each, so the payload is the pair keys plus the shared sub-DAG below those
roots — a relation over an alphabet too wide to enumerate still writes out in
the size of its diagrams. This is where it earns its keep: `Reach` is
exponential in the control states, and a reloaded copy is still reachability.

**Deferred relations.** A presentation may declare a relation now and build it
on first use. `get_relation_symbols()` lists it, a query that mentions it
triggers the build. This is how `Reach` avoids costing anything until asked
for, and it is the opt-out for every expensive relation.

**Smaller additions.** `partial_dfa` / `partial_tree_automaton`;
`restrict_alphabet`; `fold_tapes` for tree automata; `tree_order` and
`domain_within`; sentences usable as operands of a connective; an `Eq`
relation on every presentation.

### Changed

- **`autstr.buildin` is gone.** Every structure the library ships is built in,
  so the name carved nothing. Its contents moved to where their subject lives:

  | was | now |
  |---|---|
  | `autstr.buildin.presentations` | `autstr.arithmetic` (Büchi ℕ and ℤ) and `autstr.powerset` (MSO0) |
  | `autstr.buildin.tree_presentations` | `autstr.tree_arithmetic` (Skolem arithmetic) |
  | `autstr.buildin.automata` | `autstr.utils.automata_tools` |

- **`autstr.arithmetic` is a different module.** It holds the two Büchi
  presentations themselves; the old term-algebra front end
  (`VariableETerm` and friends) is replaced by the symbolic layer.
- `encode` / `decode` are now static methods on the presentations that own
  them.
- Documentation builds execute every notebook, and the repository keeps them
  output-free.

### Fixed

- **Enumeration over a product alphabet.** Every interpreted structure of
  dimension > 1 — including the shipped `Ordinal(2)` — produced unusable
  results from `iter(...)`: tapes were built by string-concatenating letters,
  which holds only while a letter is a single character, so a tuple letter was
  flattened into text no codec could read. Membership was unaffected, which is
  why it went unseen.
- **Serializing such a presentation.** JSON has no tuples, so a reloaded
  product alphabet was a set of lists (unhashable) and the padding symbol a
  list. Both are restored on load, on both engines.
- **A sentence as an operand of a connective raised `IndexError`.** In 3.1.0,
  `check('(all x.(Eq(x,x))) & (all y.(Lt(y,y)))')` crashed, and so did a
  sentence placed beside an open formula. A sentence has no free variables, so
  it evaluates to the all/none *marker* — an automaton non-empty exactly when
  the sentence is true — rather than to a relation with tapes. Placing that
  into an enclosing formula is therefore not a tape renaming, and with two
  sentences there is no tape to rename to at all. Fixed on both engines, and
  pinned across all four binary connectives, nested, and on either side of an
  open formula.
- Sentence markers that dropped the structure's alphabet, which made the
  marker's language wrong for the enclosing query.
- A universal quantifier that silently became an existential.
- Relation automata are restricted to the universe on *every* tape, not all but
  the last: a relation that still held of a non-element made universal
  sentences false on encodings that were not elements at all.
- Spliced relations are restored even when a query fails.

### Removed

- **The precompiled `.autstr` artifacts.** They saved 0.03 s, 0.23 s and
  0.44 s against building from scratch, and the built presentations are
  identical to the loaded ones relation by relation. Serialization itself is
  unchanged and fully supported — see the composition notebook.
- `scripts/gen_builtin_presentations.py`, which generated them.

### Upgrading from 3.x

```python
# 3.x
from autstr.buildin.presentations import BuechiArithmeticZ, MSO0
from autstr.buildin.tree_presentations import skolem_arithmetic
from autstr.arithmetic import integers, encode, decode

# 4.0
from autstr.arithmetic import BuechiArithmeticZ          # .encode / .decode on it
from autstr.powerset import MSO0
from autstr.tree_arithmetic import skolem_arithmetic
Z = BuechiArithmeticZ().symbolic()                        # was integers()
```

---

## v3.1.0 — July 2026

The rank-width release: new mathematics on top of the v3 engines.

### Added

- **Class-2 groups of bounded rank-width.** `CutRankGroups` (linear layouts),
  `CutRankTreeGroups` (tree layouts) and `CocycleRankWidthGroups` (distributed
  centers, microcode advice) — the advice spells out rank-≤r factorizations of
  the commutation form's crossing blocks, cut by cut.
- **The chain-ring extension** (`autstr.chain_ring`). Everything generalizes
  from F_p to R = ℤ/pᵈ: Smith normal form, saturated interfaces, the two-sided
  factorization lemma. Centers of exponent pᵈ, widths measured as module
  cut-rank, byte-identical at d = 1.
- **Factored advice letters.** Beyond ~20000 flat letters the cut-rank classes
  stream one ring entry per letter through accumulator states, making width
  r ≥ 2 over the ring representable (q+1 advice letters).
- **Implicit evaluation** (`autstr.implicit`). `check_implicit` /
  `evaluate_implicit` on every class: first-order model checking and
  satisfying-set computation that never build a query — or even a base —
  automaton, reaching members (ℤ/8 and ℤ/9 words, ℤ/4 trees, the
  distributed-center protocol) whose automata are infeasible. `ImplicitClass` /
  `ImplicitTreeClass` are presentations given purely by transition functions.
- **Graphs of bounded rank-width.** `RankWidthClass` — rank decompositions as
  advice, adjacency as a bilinear form on r-bit interface vectors, full MSO.

### Changed

- `show_diagram` no longer opens an external image viewer by default; pass
  `view=True` for the old behavior.

---

## v3.0.0 — July 2026

From strings to trees, with the transition representation replaced underneath
both engines.

### Added

- **Tree-automatic structures.** `autstr.sparse_tree_automata` (bottom-up tree
  automata), `autstr.tree_presentations` and `autstr.tree_uniform` — the tree
  counterparts of the whole stack. New members: **Skolem arithmetic** (ℕ, ·),
  graphs of bounded **tree-width** and **clique-width** with full MSO, and
  tree-indexed **extraspecial p-groups**. Cross-validated by embedding the
  string engine's Büchi arithmetic into the tree engine and re-deciding every
  sentence through both.
- **Composing presentations** (`autstr.composition`): disjoint union,
  synchronous and asynchronous direct products of automatic structures, union
  of uniformly automatic classes, and the direct-product closure of a class.
  Composed, they present every finite direct product of index-≤2 cyclic groups
  and extraspecial p-groups, from either family, and decide that such a product
  is abelian exactly when all of its factors are.

### Changed

- **Transitions are shared multi-terminal BDDs** over the symbol's digits, in
  both engines (`autstr.mtbdd`). `expand` became a variable renaming,
  `complement` stopped touching diagrams at all, and `minimize` became one
  `apply` per state per round. Queries impossible for lack of alphabet width
  now compile: an arity-5 relation over a 14-letter alphabet (14⁵ = 537 824
  flat symbols) went from *infeasible* to 0.2 s; tree-depth-4 bipartiteness
  from 17 s to 0.4 s. The test suite went from ~2 min to ~35 s.

---

## v2.0.0 — July 2026

### Added

- The whole uniformly-automatic layer: the generic advice machinery, bounded
  tree-depth and pathwidth graphs with MSO, finite Boolean algebras, finite
  abelian groups, the ℤ[1/p] presentations, and the non-abelian group classes —
  each verified against exhaustive or exact ground-truth oracles.
- The [benchmark suite](https://github.com/fariedabuzaid/AutStr/tree/main/benchmarks) and the documentation site.

### Changed

- The automata core was profiled and rewritten as batched, sparsity-aware
  NumPy: a **10²–10³× speedup** (the reference query dropped from 85 s to
  0.03 s), with linear memory.
- JAX went from a hard dependency to an optional accelerator; NumPy is the
  canonical core.

---

## v1.x — July 2025

Added the sparse-DFA backend, serialization, and the MSO0 finite-powerset
structure; modernized packaging.

---

## v1.0 — 2022

The original library and its arithmetic front end.
