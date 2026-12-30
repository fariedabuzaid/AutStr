# Review checklist for agent changes

Read by the implementation agent before it writes code and by the internal
reviewer before a change is pushed (`.github/workflows/implement.yml`). Every
item comes from a finding of a code review on an earlier agent pull request;
the PR numbers say where. Add an item when a review finds a new kind of
mistake, with the PR number, and keep each item short and checkable.

## Empty, trivial and boundary cases

- **The degenerate instance.** Every public constructor and method works, or
  fails with a clear `ValueError`, on the smallest instances: the empty
  language or relation, a one-element structure, the trivial group (no
  generators), rank or arity 0, the empty word. A relation over no symbols
  is the empty relation, not a syntax error (`'Eq(x,y) & not Eq(x,y)'`), and
  an axiom check must fail, not pass vacuously, when the domain is empty.
  Test each of them. (#85, #86)
- **Natural-number and value domains.** A set of naturals answers `False` for
  `-1`, `True`, `1.5` and other non-naturals instead of answering by
  arithmetic; `bool` is not an `int` here. Constructors reject such members
  with a `ValueError` whose message stays readable for mixed input. (#81)

## Public inputs: words, symbols and automata

- **Only words of the language.** Methods that take words (`in_language`,
  `word_problem`, `multiply`, `represent`, ...) reject the padding symbol and
  unknown letters, or return `False`, instead of treating them as letters or
  raising `KeyError`. (#85, #86)
- **Reserved symbols and tape counts.** A factory that takes automata checks
  them before use: the padding symbol is not a valid alphabet letter (and not
  `-1` or another sentinel the engine uses), and every automaton has the
  number of tapes its role requires. Order the checks so that the clearest
  error comes first (the padding check before the tape count). (#85, #86)

## Logic and the symbolic layer

- **Fresh binders.** Formulas built inside library code take their bound
  variables from `ctx.fresh_name(taken)` with `taken` including
  `expr.all_names` of everything they combine. Fixed names like `x` capture
  the caller's variables. Test with a caller formula that uses the same
  names. (#81)
- **Quantifier and tape cost.** Each quantifier and each extra free variable
  adds a projection or a tape; a formula with k+1 free variables where k
  would do, or a nesting that could be a path, makes automata explode. Build
  the formula with the fewest free variables and nest quantifiers along the
  path. (#85)
- **Mathematical claims in docs.** Statements about what is first-order
  definable, decidable or equivalent are checked, with the source. For
  example, the FO axioms do not express connectedness or freeness of a Cayley
  graph; "exactly" claims need a proof or a reference. (#85, #86)

## Cost and size

- **Bounds from measurements.** Caps on ranks, sizes or lengths come from a
  measurement in the sandbox (time and memory), stated in the docstring, not
  from a guess; a cap that rejects cases that run in seconds is a defect too.
  (#85)
- **No work that is not needed.** Indices, caches and precomputations are
  built only on the path that uses them. (#84)
- **Shortest or canonical results.** If a method promises a shortest word, a
  normal form or a minimal automaton, test that promise against brute force
  on small cases, not only that the result is valid. (#85)

## Tests

- **Tests that fail without the fix.** Every check and every bug fix has a
  test that fails when the check or fix is removed. Fixtures for "broken"
  inputs break exactly one property, so that the test shows which check
  catches it. (#85)
- **Independent reference.** Compare against brute force on small elements,
  the defining law, or known values, not against the code under test.
- **Imports in tests.** Test modules import shared helpers as
  `from test_automata_tools import ...`, like the existing modules, never
  `from tests.... import`: that only resolves under `python -m pytest`, not
  under the `pytest` that CI runs. Run the tests with `pytest`. (#94)
- **Fast tier.** A test that takes more than about 5 s goes into the `SLOW`
  set in `tests/conftest.py`; pull requests run only the fast tier. (#86)
- **Parameters of benchmarks.** Benchmark scripts honour the options they
  accept (an explicit `--max-exp` overrides the profile). (#84)

## Design and process

- **One copy of each thing.** No duplicated modules, functions or blocks
  (check the whole file after large edits). Reuse the engines, the symbolic
  layer, composition and interpretations instead of re-implementing them.
  (#81)
- **Sources read, not summarized.** Every cited source the code relies on is
  fetched with WebFetch (it has internet access; only the sandbox is offline)
  and checked at the places the code uses: definitions, conventions (what is
  counted, which norm, Θ or O), assumptions. The PR's Source check names the
  URLs and places. Repeating the proposal's summary is not a check. (#94)
- **Simplest approach.** If the task allows several approaches, take the
  simplest one that meets it. No process-wide side effects (patched globals,
  environment changes) unless the task asks for them.
- **Supported range.** If the task states a supported range (sizes, ranks,
  arities), test its ends. Outside it, results must not be silently wrong:
  raise, warn or document the limit.
- No new dependencies, no network access at import or run time; do not
  touch `.github/`, `pyproject.toml`, `uv.lock` or `poetry.lock`.
