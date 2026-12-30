# The landscape of automatic structures: coverage map

This file maps what the field of word- and tree-automatic structures
contains and what AutStr implements. The monthly scout reads it to pick
**coverage** proposals and may file `kind:landscape` proposals to extend or
correct it. Every merged change updates the status of the entries it covers.

**Status:** `done` (implemented; module given) · `partial` (part of it is
implemented, the note says what is missing) · `proposed` (open issue, number
given) · `open` (not started) · `research` (open question or direction
without a known algorithm; proposals only with a concrete, testable step) ·
`negative` (known not to be automatic or not decidable; kept as a reference
and as a test oracle, nothing to implement).

**Priority** (for `open` entries): `P1` (classic, expected in any library of
the field), `P2` (valuable), `P3` (nice to have).

References are short and meant to orient. An entry marked *(check)* was
seeded from memory, and the source has to be verified before anything is
implemented from it.

## 1. Word-automatic structures

| Entry | Status | Pri | Module / note | Reference |
|---|---|---|---|---|
| Presburger and Büchi arithmetic over ℕ and ℤ | done | | `arithmetic` | Büchi 1960; Bruyère et al. 1994 |
| ℤ[1/p] (localizations) | done | | `algebra` | |
| Finite subsets of ℕ (MSO0), WS1S via FO | done | | `powerset` | Büchi 1960 |
| Finite Boolean algebras (class) | done | | `algebra` | |
| Ordinals below ω^ω | done | | `ordinals` | Delhommé 2004 |
| Configuration graphs of Turing machines | done | | `turing` | Khoussainov–Nerode 1995 |
| Integer grids ℤⁿ, regular trees | done | | `infinite_graphs` | |
| Dense linear order (ℚ, <) | done | | `orders`: `{0,1}*·1`, lexicographic | Khoussainov–Minnes 2010 (arXiv:0809.3430); Khoussainov–Nerode 1995 |
| Library of automatic linear orders: ω, ω*, ζ, η, sums, products, ω-sums, shuffles | partial | P1 | ω (`ordinals`), ω*, ζ, η=ℚ (`orders`) done; sums, products, ω-sums, shuffles and FC-rank / Hausdorff-rank tests missing | Khoussainov–Rubin–Stephan 2005 *(check)* |
| Interval Boolean algebra of ω and its finite powers (the only infinite automatic Boolean algebras) | done | | `boolean_algebras`: FC(ℕ)^k, tail-bit words; 2^k classes modulo finite difference (characterization theorem itself not verified) | Khoussainov–Nies–Rubin–Stephan 2004 |
| Prüfer groups ℤ(p^∞) and automatic torsion abelian groups | open | P2 | | Khoussainov–Nies–Rubin–Stephan 2004 *(check)* |
| Automatic equivalence structures, unary structures, injection structures | open | P3 | classification results as tests | Khoussainov–Rubin–Stephan *(check)* |
| Pushdown graphs (level 1) and prefix-recognizable graphs | partial | P2 | level 2 collapsible in `collapsible`; plain pushdown / prefix-recognizable graphs as their own factories missing | Muller–Schupp 1985; Caucal 1996 |
| Rational / synchronized rational graphs | open | P2 | | Morvan 2000; Rispal *(check)* |
| Automatic structures of bounded degree (FO model checking via locality) | research | P2 | | Kuske–Lohrey 2008 |
| Random graph, (ℚ, +), infinite fields and integral domains | negative | | not automatic; usable as documentation of limits | Delhommé 2004; Tsankov 2011; Khoussainov–Nies–Rubin–Stephan 2004 |

## 2. Tree-automatic structures

| Entry | Status | Pri | Module / note | Reference |
|---|---|---|---|---|
| Skolem arithmetic (ℕ, ·) | done | | `tree_arithmetic` | Blumensath 1999 |
| Ordinals below ω^(ω^ω) | done | | `ordinals.TreeOrdinal` | Delhommé 2004 |
| Countable atomless Boolean algebra | done | | `tree_algebra` | |
| Level-2 collapsible pushdown graphs, reachability | done | | `collapsible`, `collapsible_reach` | Kartzow 2010 |
| Every word-automatic structure as a tree-automatic one (engine transfer) | done | | `transfer.to_tree_presentation` (marker-rooted chain trees, so ε is kept; reversal-determinization per automaton; also over product alphabets; deferred relations stay deferred) | Blumensath–Grädel 2000 |
| Tree-automatic linear orders and their ranks | open | P2 | | Jain–Khoussainov–Schlicht–Stephan 2016 *(check)* |
| Tree-automatic Boolean algebras beyond the atomless one | open | P2 | | Bárány / Huschenbett *(check)* |
| Tree-automatic presentations of free and free abelian monoids/groups | research | P2 | which are tree-automatic as algebraic structures | *(check)* |
| Higher levels of collapsible / higher-order pushdown graphs (level ≥ 3) | research | P3 | | Kartzow 2011 *(check)* |
| Structures known not to be tree-automatic (e.g. the random graph) | negative | | | Delhommé 2004 *(check)* |

## 3. Groups, monoids and Cayley graphs

| Entry | Status | Pri | Module / note | Reference |
|---|---|---|---|---|
| Finite abelian groups (class) | done | | `groups` | |
| Index-2 cyclic extensions, extraspecial p-groups, infinite extraspecial group | done | | `groups` | |
| Class-2 groups of bounded rank-width (cut-rank), chain-ring centers, distributed centers | done | | `groups`, `cocycle_groups`, `chain_ring` | Abu Zaid et al. |
| Counting toolkit for finite class-2 members: k(G), centralizers, centre, order statistics, word-equation counts (#98) | done | | `group_counting` (word and tree classes, via `implicit`); k(G) and equations quantifier-free, `center_size` uses a quantified formula (no linear bound) | Abu Zaid (preprint), prop. "counting solutions", cor. "conjugacy classes" |
| Tree-indexed extraspecial and cut-rank tree groups | done | | `tree_groups` | |
| Cayley graphs of ℤⁿ and free monoids/groups | done | | `infinite_graphs` | |
| Automatic groups in the sense of Epstein et al.: normal forms + multiplier automata as presentations of their Cayley graphs (free groups, surface groups, braid groups, hyperbolic groups) | partial | P1 | `cayley_automatic`: `cayley_automatic_group(generators, language, equality, multipliers)` builds the Cayley graph from user-supplied automata (word problem, FO axiom checks); built-in `free_group(n)`, `free_abelian_group(n)`. Missing: surface/braid/hyperbolic groups, fellow-traveller check, tree counterpart | Epstein et al. 1992 |
| Cayley-automatic groups: Baumslag–Solitar BS(1,n), lamplighter ℤ₂≀ℤ, Heisenberg group | partial | P1 | `cayley_automatic`: `lamplighter_group()` (verified against the wreath-product law), `heisenberg_group()` (H₃(ℤ), carry automata verified against matrix multiplication) and the generic factory. Missing: BS(1,n) (no verified automata yet) | Kharlampovich–Khoussainov–Miasnikov 2011 |
| FA-presentable finitely generated groups (virtually abelian) | open | P2 | presentations from a finite-index abelian subgroup | Oliver–Thomas 2005 |
| Automatic semigroups and monoids (Campbell–Robertson–Ruškuc–Thomas) | open | P2 | | Campbell et al. 2001 |
| Nilpotent groups of class ≥ 3 as uniformly automatic classes | research | P2 | extension of the class-2 machinery | |
| Tree-automatic presentations of finitely generated groups beyond FA-presentable ones | research | P3 | | *(check)* |

## 4. Uniformly automatic classes

| Entry | Status | Pri | Module / note | Reference |
|---|---|---|---|---|
| Graphs of bounded tree-depth and pathwidth (word) | done | | `graphs` | |
| Graphs of bounded tree-width, clique-width, rank-width (tree) | done | | `tree_graphs` | Courcelle 1990 |
| Advice-automatic structures and uniformly automatic classes (framework) | done | | `uniform`, `tree_uniform` | Abu Zaid–Grädel–Reinhardt 2017 *(check)* |
| Graphs of bounded linear clique-width / linear rank-width (word) | open | P1 | word counterpart of the clique-width class | |
| Cographs and graphs of bounded shrub-depth | open | P2 | shrub-depth is the dense analogue of tree-depth | Ganian et al. 2012 |
| Structures of bounded tree-width beyond graphs (relational structures, hypergraphs) | open | P2 | | Courcelle–Engelfriet 2012 |
| Finite distributive lattices, finite linear orders with unary predicates (words as structures) | open | P3 | | |
| Bounded twin-width classes | research | P3 | FO model checking is FPT, but no uniformly automatic presentation is known | Bonnet et al. 2020 |

## 5. Constructions and meta-theorems

| Entry | Status | Pri | Module / note | Reference |
|---|---|---|---|---|
| FO interpretations, quotients by definable equivalences | done | | `interpretations` | Blumensath–Grädel 2000 |
| Disjoint union, direct product, class union, direct-product closure | done | | `composition` | |
| Set / MSO interpretations (graphs over vertex sets) | partial | P2 | used inside the graph classes; no general finite-set interpretation API | Colcombet–Löding 2007 |
| Feferman–Vaught style generalized products | open | P2 | | Feferman–Vaught 1959; Blumensath *(check)* |
| Tree-automatic presentations of structures interpretable in tree-automatic ones (tree engine parity of `interpretations`) | partial | P2 | check what the tree engine lacks | |
| Isomorphism invariants that are computable for specific families (ordinal rank, Cantor–Bendixson rank, FC-rank) | open | P2 | | Khoussainov–Minnes *(check)* |

## 6. Logic and decision procedures

| Entry | Status | Pri | Module / note | Reference |
|---|---|---|---|---|
| FO model checking, enumeration in length-lexicographic order | done | | `presentations`, `tree_presentations`, `symbolic`; a leading ∃ block (or ∀ block of a sentence) is one emptiness test, no projection (`utils.logic.leading_block_query`) | |
| Infinity quantifier ∃^∞ | done | | `symbolic`, `utils.automata_tools` | Blumensath–Grädel 2000; Klimmer–Kuske–Pfau, arXiv:2611.30944 (∃^∞ on a synchronous automaton costs no more than ∃; (n−1)-EXPSPACE-complete for Σn[∃,∃^∞], Thm 4.1) |
| Modulo-counting quantifiers ∃^(k mod m) | partial | P1 | `Formula.exmod` in `symbolic`, `utils.automata_tools.exmod_automaton`; word engine on single structures only, tree engine and classes missing | Khoussainov–Rubin–Stephan 2004; Kuske–Lohrey 2006 (injective presentations; finite-word ones can be assumed injective); hardness: Klimmer–Kuske–Pfau, arXiv:2611.30944, Thm 5.1 |
| Ramsey quantifiers (infinite cliques / homogeneous sets) | open | P2 | | Rubin 2008; Kuske–Lohrey 2010 *(check)* |
| Counting: number of witnesses as a function, finiteness, growth of definable relations | partial | P2 | `utils.automata_tools.count_by_length`, `count_tuples_by_norm`, `growth_class`; `AutomaticPresentation.count/.growth`, `Formula.count/.growth` (word engine, single structures; counts tuples by norm, growth finite / polynomial of degree d / exponential); tree engine, classes and witness-count functions missing | Blumensath, LMCS 22(1) 2026, arXiv:2505.22821, §2 (element length; ‖ā‖ is used for tuples in Lemma 5.2 without a definition; the max of component lengths, the convolution length of Def. 2.1(a), is the consistent reading and our convention) and Def. 3.1 (cumulative count ≤ n; the tuple norm "longest component, exactly n" is this library's convention); Krieger–Rampersad–Shallit, arXiv:0711.4990 (2007), Thm 5 / §3.1 (order Θ(m^(k-1)), words of exact length m; our d = k−1) and §3.2 (classes after Lemma 8); see also Gawrychowski–Krieger–Rampersad–Shallit, DLT 2008 (LNCS 5257) / IJFCS 21(4) 2010, the extended version (not read, no section numbers cited) |
| Uniformization / definable Skolem functions (least witness) as a public API | open | P2 | | |
| Reachability for pushdown-like automatic graphs | partial | P2 | level 2 done; generic saturation (pre*/post*) missing | Bouajjani–Esparza–Maler 1997 |
| Complexity-aware evaluation: elimination order of quantifiers, formula DAGs | open | P2 | | Elgaard–Klarlund–Møller 1998 (MONA) |

## 7. Engine algorithms

| Entry | Status | Pri | Module / note | Reference |
|---|---|---|---|---|
| Sparse word and tree automata, batched numpy | done | | `sparse_automata`, `sparse_tree_automata` | |
| Shared multi-terminal BDDs for symbols | done | | `mtbdd` | Klarlund–Møller (MONA) |
| JAX-batched word acceptance | done | | `SparseDFA.accepts_batch` | |
| Moore minimization (word and tree) | done | | | |
| Hopcroft / Valmari partition refinement (n log n) | partial | P2 | word engine: `SparseDFA.minimize` (Hopcroft worklist over diagrams); tree `minimize` still Moore | Hopcroft 1971; Valmari 2012 |
| Antichain / simulation-based inclusion, universality, emptiness of projections | open | P1 | avoids full determinization | De Wulf et al. 2006; Abdulla et al. 2010 |
| Batched acceptance for tree automata (numpy / JAX) | partial | P2 | parity with the word engine | NumPy `SparseTreeAutomaton.accepts_batch` / `run_forest` done (#92); JAX variant open |
| Symbolic automata (predicates over large alphabets) | research | P3 | overlaps with the MTBDD store | D'Antoni–Veanes 2017 |

## 8. Implicit and succinct representations

| Entry | Status | Pri | Module / note | Reference |
|---|---|---|---|---|
| On-the-fly FO evaluation without materialized automata | done | | `implicit`, `check_implicit` on the class layer | |
| Implicit evaluation for every uniformly automatic class (graphs included) | partial | P1 | check which classes lack `_implicit_atoms` | |
| Symbolic state-set representations for on-the-fly powerset (BDDs over register bits, affine subspaces over Z/p) | research | P1 | register automata of the group classes have linear structure | |
| Linear-algebraic automata (weighted / linear representations, minimization by linear algebra) | research | P2 | | Schützenberger 1961; Berstel–Reutenauer |
| Representations of definable sets with fast operations that avoid the large constants of explicit automata | research | P1 | the long-term direction; proposals must name a concrete, testable step | |

## 9. Transfer and refactoring candidates

Seeded from a quick look at the code; the scout refines these by reading it.

| Entry | Status | Pri | Note |
|---|---|---|---|
| Letter/alphabet compaction for uniform classes: check whether `cocycle_groups` letters can be shared with `graphs` | research | P2 | no such function exists yet (a former `merge_letters` parameter of `CocycleRankWidthGroups` was removed, see `FINALIZING.md`) |
| Compiler techniques of the group classes (static invariant tracking, register normalization) for the graph classes *(check)* | research | P2 | no function of this name found in `groups`, `cocycle_groups`, `graphs`; name a concrete one before proposing |
| MTBDD-based symbol handling everywhere the tree engine still enumerates symbols | open | P2 | |
| Word/tree parity audit: features that exist on only one engine | open | P2 | one issue per concrete gap |
| Shared code between `graphs` / `tree_graphs` and `groups` / `tree_groups` | open | P3 | |

## Later phases (out of scope for now)

ω-word- and ω-tree-automatic structures; Kronecker graphs (graph-ML
tensor-product models). See `MISSION.md`.
