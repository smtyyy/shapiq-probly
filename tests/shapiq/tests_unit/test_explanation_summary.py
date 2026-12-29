"""Model spread is defined on aligned terms and retains each model's baseline."""

from __future__ import annotations

import numpy as np
import pytest

from shapiq import ExactComputer, ExplanationSummary, InteractionValues, summarize_explanations


def _explanation(scores, *, baseline=0.0, estimated=False):
    return InteractionValues(
        scores,
        n_players=2,
        index="SV",
        min_order=1,
        max_order=1,
        estimated=estimated,
        baseline_value=baseline,
    )


def test_alignment_preserves_member_order_and_signed_scores(tmp_path):
    a = _explanation({(0,): 0.0, (1,): -3.0}, baseline=1.0)
    b = _explanation({(1,): -1.0, (0,): 2.0}, baseline=5.0)
    result = summarize_explanations({"b": b, "a": a})
    assert isinstance(result, ExplanationSummary)
    assert result.member_ids == ("b", "a")
    assert result.terms == ((0,), (1,))
    np.testing.assert_array_equal(result.values, [[2.0, -1.0], [0.0, -3.0]])
    np.testing.assert_array_equal(result.column((1,)), [-1.0, -3.0])
    np.testing.assert_array_equal(result.baselines, [5.0, 1.0])
    assert result.mean.dict_values == {(0,): 1.0, (1,): -2.0}
    assert result.mean.baseline_value == 3.0
    assert not result.mean.estimated
    assert result.baseline_std == 2.0
    assert result.std == {(0,): 1.0, (1,): 1.0}
    assert "n_members=2" in repr(result)
    reordered = summarize_explanations({"a": a, "b": b})
    assert reordered.mean == result.mean
    assert reordered.std == result.std
    assert reordered.member("b").dict_values == b.dict_values

    path = tmp_path / "b.json"
    result.member("b").save(path)
    restored = InteractionValues.load(path)
    assert restored.baseline_value == 5.0
    assert restored.dict_values == b.dict_values
    assert not restored.estimated


@pytest.mark.parametrize(
    ("index", "order", "key", "expected"), [("SV", 1, (0,), 0.3), ("k-SII", 2, (0, 1), -0.6)]
)
def test_opposing_models_can_have_a_constant_mean_game(index, order, key, expected):
    def probability(rows):
        a, b = rows.T
        return 0.2 + 0.6 * (a & ~b)

    first = ExactComputer(probability, n_players=2)(index=index, order=order)
    second = ExactComputer(lambda rows: 1 - probability(rows), n_players=2)(
        index=index, order=order
    )
    result = summarize_explanations({"A": first, "B": second}, implicit_zeros=True)
    np.testing.assert_allclose(result.column(key), [expected, -expected], rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.baselines, [0.2, 0.8], rtol=0, atol=1e-12)
    assert result.std[key] == pytest.approx(abs(expected), abs=1e-12)
    assert result.baseline_std == pytest.approx(0.3, abs=1e-12)
    assert result.mean.baseline_value == pytest.approx(0.5, abs=1e-12)
    for term, value in result.mean.dict_values.items():
        if term:
            assert value == pytest.approx(0, abs=1e-12)


def test_empty_interaction_can_differ_from_baseline():
    a = InteractionValues(
        np.array([0.1, 0.0, 0.0, 0.5]),
        index="SII",
        baseline_value=0.2,
        n_players=2,
        min_order=0,
        max_order=2,
    )
    result = summarize_explanations({"a": a})
    assert result.member("a").dict_values[()] == result.mean[()] == 0.1
    assert result.member("a").baseline_value == result.mean.baseline_value == 0.2
    assert result.std == {(): 0.0, (0,): 0.0, (1,): 0.0, (0, 1): 0.0}


def test_changes_to_input_or_returned_values_do_not_change_summary():
    a = _explanation({(0,): 1.0, (1,): 0.0}, baseline=0.5, estimated=True)
    a.estimation_budget = 20
    result = summarize_explanations({"a": a})
    a[(0,)] = 101.0
    a.sparsify()
    a.baseline_value = -2.0
    a.estimation_budget = 1
    result.member("a")[(0,)] = -90.0
    result.mean[(0,)] = -50.0
    result.std[(0,)] = -10.0
    result.column((0,))[:] = -3
    result.values[:] = -1
    result.baselines[:] = 1
    assert result.member("a").dict_values == {(0,): 1.0, (1,): 0.0}
    assert result.member("a").baseline_value == 0.5
    assert result.mean[(0,)] == 1.0
    assert result.mean.estimation_budget == result.member("a").estimation_budget == 20
    assert result.std[(0,)] == 0.0


def test_missing_terms_are_never_silently_replaced_by_zero():
    a = _explanation({(0,): 0.0, (1,): 2.0})
    b = _explanation({(1,): 2.0})
    with pytest.raises(ValueError, match="Missing terms"):
        summarize_explanations({"a": a, "b": b})

    result = summarize_explanations({"b": b})
    with pytest.raises(KeyError):
        result.member("a")
    with pytest.raises(KeyError):
        result.column((0,))


def test_only_complete_exact_games_can_explicitly_restore_implicit_zero_pairs():
    def additive(rows):
        return rows.sum(axis=1).astype(float)

    exact = ExactComputer(additive, n_players=2)(index="k-SII", order=2)
    product = ExactComputer(lambda rows: rows.prod(axis=1), n_players=2)(index="k-SII", order=2)
    result = summarize_explanations({"a": exact, "b": product}, implicit_zeros=True)
    assert result.terms == ((), (0,), (1,), (0, 1))
    assert result.std[(0, 1)] == 0.5
    assert result.mean.dict_values[(0, 1)] == 0.5
    assert result.member("a").dict_values[(0, 1)] == 0.0
    with pytest.raises(ValueError, match="complete exact"):
        summarize_explanations(
            {"a": _explanation({(0,): 1.0}, estimated=True)}, implicit_zeros=True
        )


@pytest.mark.parametrize("invalid", [True, np.bool_(1), 1.0])
@pytest.mark.parametrize("implicit_zeros", [True, False])
def test_term_validation_precedes_equality_comparisons(invalid, implicit_zeros):
    a = _explanation({(1,): 0.1})
    b = _explanation({(invalid,): 0.5})
    for members in ({"a": a, "b": b}, {"b": b, "a": a}):
        with pytest.raises(ValueError, match="Invalid interaction"):
            summarize_explanations(members, implicit_zeros=implicit_zeros)
    with pytest.raises(KeyError):
        summarize_explanations({"a": a}).column((invalid,))


@pytest.mark.parametrize("term", [(1, 0), (1, 1), (-1,), (2,), (0.5,)])
def test_invalid_player_tuples_cannot_silently_become_zero(term):
    explanation = InteractionValues(
        {term: 0.7}, index="k-SII", n_players=2, min_order=1, max_order=2
    )
    with pytest.raises(ValueError, match="Invalid interaction"):
        summarize_explanations({"a": explanation})


@pytest.mark.parametrize(
    ("attribute", "value"),
    [
        ("index", "BV"),
        ("n_players", 3),
        ("min_order", 0),
        ("max_order", 2),
        ("estimated", True),
        ("estimation_budget", 1),
    ],
)
def test_summary_rejects_mismatched_metadata(attribute, value):
    a = _explanation({(0,): 0.3})
    b = _explanation({(0,): 0.3})
    setattr(b, attribute, value)
    with pytest.raises(ValueError, match="metadata"):
        summarize_explanations({"a": a, "b": b})


@pytest.mark.parametrize(
    ("attribute", "value"),
    [("index", "unknown"), ("min_order", -1), ("max_order", 3), ("estimation_budget", -1)],
)
def test_summary_rejects_invalid_shared_metadata(attribute, value):
    a = _explanation({(0,): 0.3})
    setattr(a, attribute, value)
    with pytest.raises(ValueError, match="metadata"):
        summarize_explanations({"a": a})


@pytest.mark.parametrize("invalid", [[None], {"a": None}])
def test_summary_requires_a_mapping_of_explanations(invalid):
    with pytest.raises(TypeError, match="InteractionValues"):
        summarize_explanations(invalid)


@pytest.mark.parametrize("invalid", ["False", 1])
def test_implicit_zeros_requires_an_explicit_flag(invalid):
    with pytest.raises(TypeError, match="implicit_zeros"):
        summarize_explanations({"a": _explanation({(0,): 0.3})}, implicit_zeros=invalid)


def test_summary_requires_named_member_explanations_and_finite_values():
    valid = _explanation({(0,): 0.3})
    with pytest.raises(ValueError, match="At least one"):
        summarize_explanations({})
    with pytest.raises(ValueError, match="IDs"):
        summarize_explanations({" ": valid})
    for invalid in [_explanation({(0,): np.nan}), _explanation({(0,): 1}, baseline=np.inf)]:
        with pytest.raises(ValueError, match="finite"):
            summarize_explanations({"a": invalid})
    inconsistent = InteractionValues.from_first_order_array(np.array([1.0]), "SV")
    inconsistent[()] = 3
    with pytest.raises(ValueError, match="empty interaction"):
        summarize_explanations({"a": inconsistent})
