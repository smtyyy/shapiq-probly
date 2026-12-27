"""Model spread is defined on aligned terms and retains each model's baseline."""

from __future__ import annotations

import numpy as np
import pytest

from shapiq import ExactComputer, InteractionValues
from shapiq.probly import summarize_explanations

pytest.importorskip("probly")


def _explanation(scores, *, baseline=0.0, n_players=2):
    return InteractionValues(
        scores,
        n_players=n_players,
        index="SV",
        min_order=1,
        max_order=1,
        estimated=False,
        baseline_value=baseline,
    )


def test_different_orders_and_baselines_are_aligned_by_term():
    first = _explanation({(0,): 0.0, (1,): -3.0}, baseline=1.0)
    second = _explanation({(1,): -1.0, (0,): 2.0}, baseline=5.0)
    result = summarize_explanations({"a": first, "b": second})
    assert result.members["a"].baseline_value == 1
    assert result.members["b"].baseline_value == 5
    assert result.mean.dict_values == {(0,): 1.0, (1,): -2.0}
    assert result.mean.baseline_value == 3.0
    assert result.mean.estimated is False
    assert result.baseline_std == 2.0
    assert result.std == {(0,): 1.0, (1,): 1.0}


@pytest.mark.parametrize(("index", "order"), [("SV", 1), ("k-SII", 2)])
def test_opposing_models_can_have_a_constant_mean_game(index, order):
    def probability(rows):
        a, b = rows.T
        return 0.2 + 0.6 * (a & ~b)

    first = ExactComputer(probability, n_players=2)(index=index, order=order)
    second = ExactComputer(lambda rows: 1 - probability(rows), n_players=2)(
        index=index, order=order
    )
    result = summarize_explanations({"A": first, "B": second})
    for term, value in result.mean.dict_values.items():
        if term:
            assert value == pytest.approx(0.0)
    key = (0,) if order == 1 else (0, 1)
    expected = 0.3 if order == 1 else -0.6
    assert first[key] == pytest.approx(expected)
    assert second[key] == pytest.approx(-expected)
    assert result.std[key] == pytest.approx(abs(expected))
    assert result.baseline_std == pytest.approx(0.3)
    assert result.mean.baseline_value == pytest.approx(0.5)


def test_missing_terms_are_never_replaced_by_zero():
    with pytest.raises(ValueError, match="Interaction keys"):
        summarize_explanations(
            {
                "a": _explanation({(0,): 0.0, (1,): 2.0}),
                "b": _explanation({(1,): 2.0}),
            }
        )


def test_changes_to_input_or_returned_values_do_not_change_summary():
    first = _explanation({(0,): 1.0, (1,): 0.0})
    second = _explanation({(0,): 3.0, (1,): 2.0})
    result = summarize_explanations({"a": first, "b": second})
    first[(0,)] = 101.0
    first.sparsify()
    result.members["a"][(0,)] = -90.0
    result.mean[(0,)] = -50.0
    result.std[(0,)] = -10.0
    assert result.members["a"].dict_values == {(0,): 1.0, (1,): 0.0}
    assert result.mean[(0,)] == 2.0
    assert result.std[(0,)] == 1.0


@pytest.mark.parametrize("invalid", [True, np.bool_(1), 1.0])
@pytest.mark.parametrize("implicit_zeros", [True, False])
def test_member_term_validation_precedes_equality_comparisons(invalid, implicit_zeros):
    a = _explanation({(1,): 0.1})
    b = _explanation({(invalid,): 0.5})
    for members in ({"a": a, "b": b}, {"b": b, "a": a}):
        with pytest.raises(ValueError, match="Invalid interaction"):
            summarize_explanations(members, implicit_zeros=implicit_zeros)


def test_summary_validates_members_and_metadata():
    valid = _explanation({(0,): 0.3})
    assert summarize_explanations({"one": valid}).std[(0,)] == 0
    with pytest.raises(ValueError, match="At least one"):
        summarize_explanations({})
    with pytest.raises(ValueError, match="IDs"):
        summarize_explanations({" ": valid})
    with pytest.raises(TypeError, match="InteractionValues"):
        summarize_explanations({"invalid": None})
    with pytest.raises(ValueError, match="metadata"):
        summarize_explanations({"a": valid, "b": _explanation({(0,): 0.3}, n_players=3)})
    with pytest.raises(ValueError, match="finite"):
        summarize_explanations({"a": _explanation({(0,): np.nan})})


def test_complete_exact_games_can_explicitly_restore_implicit_zero_pairs():
    def additive(rows):
        return rows.sum(axis=1).astype(float)

    exact = ExactComputer(additive, n_players=2)(index="k-SII", order=2)
    result = summarize_explanations({"A": exact, "B": exact}, implicit_zeros=True)
    assert result.std[(0, 1)] == 0.0
    assert result.mean.dict_values[(0, 1)] == 0.0


@pytest.mark.parametrize("term", [(1, 0), (1, 1), (-1,), (2,), (0.5,)])
def test_invalid_player_tuples_cannot_silently_become_zero(term):
    explanation = InteractionValues(
        {term: 0.7}, index="k-SII", n_players=2, min_order=1, max_order=2
    )
    with pytest.raises(ValueError, match="Invalid interaction"):
        summarize_explanations({"a": explanation})
