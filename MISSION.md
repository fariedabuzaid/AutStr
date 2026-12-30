# Mission

AutStr is a Python library for **automatic structures**: infinite structures
and classes of finite structures presented by finite automata (word or tree),
queried with first-order logic and its decidable extensions, and turned into
exact computer algebra, decision procedures and linear-time algorithms.

The long-term goal is to cover the established theory of word- and
tree-automatic structures, to follow new results in the field, and to make
the engine fast enough that these presentations are practical. This file is
the contract for what the library takes in. It is written for human
contributors and for the agents that scout the field and implement proposals
(`.github/workflows/scout.yml`, `.github/workflows/implement.yml`). A
technique that does not meet it is not added, however good it is in general.

The coverage map `docs/landscape.md` lists what the field contains and what
the library already implements. It is the scout's main source for coverage
proposals, and every merged change updates it.

## In scope

1. **Word-automatic structures**: presentations of concrete structures
   (arithmetics, orders, algebras, groups, graphs, configuration graphs, ...)
   with codecs, on the string engine (`AutomaticPresentation`).
2. **Tree-automatic structures**: the same on the tree engine
   (`TreeAutomaticPresentation`), including structures that are tree- but not
   word-automatic.
3. **Uniformly automatic classes** (word and tree): classes of finite or
   infinite structures presented by one tuple of automata with advice
   (bounded tree-depth, path-, tree-, clique- and rank-width graphs, group
   classes, ...).
4. **Groups and their Cayley graphs**: automatic and tree-automatic
   presentations of groups, monoids and semigroups, of their Cayley graphs,
   and of classes of them.
5. **Constructions and meta-theorems that can be computed**: closure under
   FO interpretations, quotients, products, disjoint unions, set and finite-set
   interpretations, transfer between the word and tree engines.
6. **Logic and decision procedures**: FO with the decidable extensions
   (infinity, modulo-counting, Ramsey and similar quantifiers), MSO through set
   interpretations, model checking, enumeration, counting and size questions
   about definable relations.
7. **Engine algorithms and efficiency**: construction, minimization, product
   and projection, determinization, sparse/MTBDD representations, batched
   evaluation, caching. An efficiency change comes with benchmark numbers.
8. **Implicit and succinct representations**: evaluating queries without
   materializing automata (`autstr.implicit`), and representations of the sets
   that arise there (for example linear-algebraic or symbolic ones) with fast
   algorithms on them. The large constants of explicit automata are the main
   practical limit of the field; work that lowers them is especially welcome.
9. **Transfer and refactoring across modules**: bringing an optimization or a
   technique that exists for one family (for example the group classes) to the
   others (for example the graph classes), word/tree parity, and removing
   duplication between modules.

## Out of scope (for now)

These need a different engine. They are later phases; the scout does not
propose them yet.

- **ω-word- and ω-tree-automatic structures** (Büchi, Muller, Rabin, parity
  acceptance).
- **Kronecker graphs**, the graph-ML model of stochastic graph classes built
  from tensor products. They are only loosely related to automatic structures
  (via tensor products of semigroups). Whether they belong here or in a
  separate library is decided later.
- Generic automata-library features that no automatic-structure workflow needs
  (regex engines, transducer toolkits, visualization beyond what the docs use).
- Experiment frameworks and paper experiments. Those live in their own
  repositories; `benchmarks/` keeps only benchmarks of the library.
- New hard dependencies. The core depends on `numpy`, `nltk` and `graphviz`.
  Anything else is an optional extra and is imported lazily.

## Acceptance criteria for new code

- **Correctness against a reference.** A new structure or class is tested
  against an independent reference: a brute-force model on small elements or
  members, the defining law (for example group axioms or multiplication
  tables), or known values from the literature. Codecs round-trip.
- **Both engines where it applies.** A word-engine feature that has an obvious
  tree counterpart says in the PR whether it was ported, and why not if not.
- **Efficiency claims need numbers.** A change made for speed or memory
  reports before/after numbers on a benchmark in `benchmarks/` (light profile)
  or on a new benchmark it adds. Results must stay identical.
- **The existing suite stays green** (`pytest -q -n auto`), and new tests run
  in seconds; slow cases are marked or put in benchmarks.
- **Documentation.** Docstrings with type hints that cite the source (paper,
  book, theorem); new public modules appear in the API reference; a
  `CHANGELOG.md` entry under "Unreleased"; an update of `docs/landscape.md`
  (status and module) for the entries the change covers.
- **No changes** to `pyproject.toml`, lock files or `.github/` in feature PRs.

## Attribution

- Cite the original source for every structure, presentation, construction or
  algorithm taken over, in the docstring and in the PR.
- When a presentation in the library is new (not taken from the literature),
  say so in the docstring.

## Process

1. **Proposal:** an issue labelled `proposal` (template "Proposal"), filed by
   a person or by the scout. Its `kind:*` label says what it is: coverage,
   literature, efficiency, transfer or landscape. Its `complexity:*` label
   (low, medium, high; set by the scout, changeable by a maintainer) chooses
   the model of the implementation agent: Opus for high or unrated issues,
   Sonnet otherwise.
2. **Approval:** a maintainer adds the label `agent-ready`. Nothing is
   implemented without it. Maintainer comments on the issue refine the
   proposal and are passed to the implementation agent.
3. **Implementation:** adding `agent-ready` starts the implementation agent.
   It builds on `dev`. Before anything is pushed, an independent reviewer
   (a separate agent session) checks the change against
   `.github/agent/review-checklist.md`, the mistakes found on earlier agent
   PRs; the implementer fixes the findings, and the fixes are reviewed once
   more. Then the branch `agent/issue-<n>` is pushed and the issue gets a
   comment with a link that opens the pull request against `dev`.
   **Revision:** with the PR open, removing and re-adding `agent-ready` makes
   the agent work through the unresolved review threads (maintainers and
   Copilot) and push a fix commit on top, again through the internal review.
   Resolve a thread to keep it from the agent. When a review finds a new kind
   of mistake, add it to the checklist.
4. **Merge:** always by a maintainer, into `dev`. Releases go from `dev` to
   `main`.
5. **Release:** a maintainer starts "Prepare release" (optionally with a version
   and notes for the agent). The release agent writes the changelog section,
   reviews README and documentation and writes the announcement; the version is
   set by fixed steps. Merging the PR `release/vX.Y.Z` into `dev` opens the PR
   `dev` -> `main` (opened by Actions: the maintainer approves its workflow
   runs); merging that creates a draft release. Publishing the draft archives
   on Zenodo and starts the PyPI upload, which waits for the maintainer's
   approval of the `pypi` environment; once the upload succeeded, the
   announcement is posted in GitHub Discussions.

The scout runs once a month and files at most a handful of proposals, the
most valuable first. A `kind:landscape` proposal changes `docs/landscape.md`
itself (new entries, corrections, references); it is implemented like any
other proposal.
