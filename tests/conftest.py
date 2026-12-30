"""Test tiers.

Pull requests run the fast tier (`pytest -m "not slow"`); pushes to dev and
main run everything. The tests listed here take about 4 s or more on a fast
machine and together most of the suite's time; they get the marker `slow`.
A list in one place instead of decorators, so moving a test between tiers is
a one-line change. An entry matches a test id with or without parameters.

Re-measure with `pytest -n auto --durations=30` when the suite changes.

MEMORY_HEAVY lists tests that need gigabytes of memory. They are put into one
xdist group, and `--dist loadgroup` (pyproject.toml) runs that group on a
single worker, one test after the other, so that `pytest -n auto` never runs
two of them at once (CI runners have 16 GB, the agent sandbox kills a command
at about 60 % of the RAM). Add a test here once it needs more than about 1 GB;
the same matching rules as for SLOW apply.
"""
import pytest

SLOW = {
    "tests/test_cayley_automatic.py::TestHeisenberg::test_axioms",
    "tests/test_cayley_automatic.py::TestHeisenberg::test_wrong_corner_update_fails_the_axioms",
    "tests/test_cayley_automatic.py::TestHeisenberg::test_dropping_the_corner_update_for_both_is_not_an_axiom_error",
    "tests/test_cayley_automatic.py::TestHeisenberg::test_fo_facts",
    "tests/test_cayley_automatic.py::TestHeisenberg::test_multiply_against_matrices",
    "tests/test_cayley_automatic.py::TestHeisenberg::test_multipliers_exact_on_small_elements",
    "tests/test_cocycle_groups.py::TestClaimAndVerifyChainRing::test_check_implicit_ring",
    "tests/test_cocycle_groups.py::TestClaimAndVerifyChainRing::test_z9",
    "tests/test_cocycle_groups.py::TestWidthTwo::test_scattered_ring",
    "tests/test_implicit.py::TestFunctionalReachesHeavyMembers::test_tree_multiplication_and_sentence_z4",
    "tests/test_implicit.py::TestFunctionalReachesHeavyMembers::test_word_multiplication_and_sentence",
    "tests/test_implicit.py::TestImplicitMatchesExplicit::test_tree_field",
    "tests/test_implicit.py::TestEvaluateImplicit::test_implicit_class_is_first_class",
    "tests/test_quantifier_soundness.py::test_relativized_random_formulas_against_brute_force",
    "tests/test_collapsible_reach.py::TestRegularReach::test_against_the_search",
    "tests/test_tree_interpretations.py::TestQuotients::test_a_two_dimensional_quotient",
    "tests/test_interpretations.py::TestQuotient::test_integers_as_difference_pairs_of_naturals",
    "tests/test_composition.py::TestMixedGroupProducts::test_a_product_is_abelian_exactly_when_its_factors_are",
    "tests/test_chain_ring.py::TestSaturatedHolds::test_no_counterexample_among_free_bases",
    "tests/test_clique_width.py::TestQueries::test_two_colourability_is_decided_once_for_the_whole_class",
    "tests/test_tree_groups.py::TestCutRankTreeGroups::test_pauli_triangle_balanced",
    "tests/test_boolean_algebras.py::test_operations_k2_against_model",
    "tests/test_boolean_algebras.py::test_boolean_algebra_axioms",
    "tests/test_boolean_algebras.py::test_atomic_with_infinitely_many_atoms",
    "tests/test_boolean_algebras.py::test_four_classes_for_k2",
    "tests/test_boolean_algebras.py::test_equivalence_classes_are_the_tail_vectors",
    "tests/test_group_counting.py::TestRingMembers::test_z8",
    "tests/test_group_counting.py::TestRingMembers::test_width_two_z4",
    "tests/test_group_counting.py::TestCocycleMember::test_order_classes_probability",
    "tests/test_group_counting.py::TestCocycleMember::test_centralizers_classes_centre",
    "tests/test_group_counting.py::TestCocycleMember::test_equation_systems",
    "tests/test_group_counting.py::TestCocycleMember::test_commutator_convention_against_multiply",
    "tests/test_group_counting.py::TestRunningExample::test_classes_centre_centralizers",
}

MEMORY_HEAVY = {
    # about 2.5-2.7 GB each, measured on their own (the engine keeps it until exit)
    "tests/test_cayley_automatic.py::TestHeisenberg::test_axioms",
    "tests/test_cayley_automatic.py::TestHeisenberg::test_wrong_corner_update_fails_the_axioms",
    "tests/test_cayley_automatic.py::TestHeisenberg::test_dropping_the_corner_update_for_both_is_not_an_axiom_error",
}


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: long-running test; skipped on pull requests (tests/conftest.py)")


def pytest_collection_modifyitems(config, items):
    found = set()
    for item in items:
        base = item.nodeid.split("[", 1)[0]
        if base in SLOW:
            item.add_marker(pytest.mark.slow)
            found.add(base)
        if base in MEMORY_HEAVY:
            item.add_marker(pytest.mark.xdist_group("memory-heavy"))
            found.add(base)
    # A stale entry would silently move a slow test back into the fast tier,
    # so fail loudly, but only when the whole suite is collected unfiltered.
    whole = all(arg.rstrip("/").endswith("tests") for arg in config.args)
    filtered = config.getoption("-k") or config.getoption("-m")
    stale = (SLOW | MEMORY_HEAVY) - found
    if whole and not filtered and stale:
        raise pytest.UsageError(
            f"tests/conftest.py: SLOW or MEMORY_HEAVY lists unknown tests: {sorted(stale)}")
