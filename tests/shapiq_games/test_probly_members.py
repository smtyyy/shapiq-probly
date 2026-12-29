"""Member-level checks of the optional categorical predictor."""

from __future__ import annotations

import numpy as np
import pytest

from shapiq_games.probly import ProblyPredictor

pytest.importorskip("probly")
from probly.representation.distribution import create_categorical_distribution
from probly.representation.sample import create_sample


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_named_outputs_follow_the_sample_axis(axis):
    def represent(batch):
        p = batch[:, :1]
        return create_sample(
            [create_categorical_distribution(np.column_stack([v, 1 - v])) for v in (p, 1 - p / 2)],
            sample_axis=axis,
        )

    ids = ["one", "two"]
    predictor = ProblyPredictor(represent, class_index=0, member_ids=ids, base=2)
    ids.reverse()
    scores = predictor.evaluate_outputs(np.array([[0.5], [0.2]]))
    assert predictor.member_ids == ("one", "two")
    for member, probabilities in (("one", [0.5, 0.2]), ("two", [0.75, 0.9])):
        p = np.array(probabilities)
        np.testing.assert_allclose(scores[predictor.output_key("probability", member=member)], p)
        entropy = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
        np.testing.assert_allclose(scores[predictor.output_key("entropy", member=member)], entropy)
    assert predictor.output_key("total") == "total"


@pytest.mark.parametrize("ids", [[], "one", ["one", "one"], [" "], [1], {"head"}])
def test_member_ids_require_an_ordered_sequence_of_distinct_names(ids):
    with pytest.raises(ValueError, match="member_ids"):
        ProblyPredictor(lambda x: x, member_ids=ids)


@pytest.mark.parametrize("base", [0.5, np.inf, -np.inf])
def test_nonpositive_entropy_scales_are_rejected(base):
    with pytest.raises(ValueError, match="base"):
        ProblyPredictor(lambda x: x, base=base)


def test_one_prediction_without_a_sample_cannot_be_split():
    predictor = ProblyPredictor(create_categorical_distribution, member_ids=("a",))
    with pytest.raises(ValueError, match="categorical sample"):
        predictor(np.array([[0.5, 0.5]]))


def test_ids_count_and_custom_quantifier_are_checked():
    def represent(x):
        return create_sample([create_categorical_distribution(x)] * 2, sample_axis=0)

    predictor = ProblyPredictor(represent, member_ids=("a",))
    with pytest.raises(ValueError, match="Expected 1 members, got 2"):
        predictor(np.array([[0.4, 0.6]]))
    with pytest.raises(ValueError, match="built-in quantifier"):
        ProblyPredictor(represent, member_ids=("a",), quantifier=lambda x: {"x": x})


def test_member_subset_is_selected_before_quantification(monkeypatch):
    from probly import quantification

    calls = []
    original = quantification.entropy

    def track(distribution, **kwargs):
        calls.append(distribution.shape)
        return original(distribution, **kwargs)

    def represent(batch):
        return create_sample(
            [create_categorical_distribution(batch**power) for power in (1, 2, 3)],
            sample_axis=1,
        )

    predictor = ProblyPredictor(represent, member_ids=("p", "q", "r"))
    rows = np.array([[0.2, 0.8]])
    keys = [predictor.output_key("entropy", member=name) for name in ("r", "p")]
    monkeypatch.setattr(quantification, "entropy", track)
    selected = predictor.evaluate_outputs(rows, outputs=keys)
    assert list(selected) == keys
    assert calls == [(2, 1)]
    full = predictor.evaluate_outputs(rows)
    for name in keys:
        np.testing.assert_array_equal(selected[name], full[name])


@pytest.mark.parametrize(
    ("name", "member", "match"),
    [
        ("entropy", "X", "Unknown member"),
        ("total", "a", "member output"),
        ("probability", "a", "class_index"),
    ],
)
def test_invalid_member_selection_fails_without_inference(name, member, match):
    predictor = ProblyPredictor(lambda _: pytest.fail("unexpected inference"), member_ids=("a",))
    with pytest.raises(ValueError, match=match):
        predictor.output_key(name, member=member)


def test_explanation_rows_can_be_quantified_as_a_probly_sample():
    from probly.quantification import sample_variance

    from shapiq import ExactComputer, summarize_explanations

    def predict(rows):
        return 0.2 + 0.6 * (rows[:, 0] & ~rows[:, 1])

    first = ExactComputer(predict, n_players=2)(index="SV", order=1)
    other = ExactComputer(lambda rows: 1 - predict(rows), n_players=2)(index="SV", order=1)
    summary = summarize_explanations({"a": first, "b": other})
    sample = create_sample(summary.values, sample_axis=0)
    expected = [summary.std[term] ** 2 for term in summary.terms]
    np.testing.assert_allclose(sample_variance(sample), expected, atol=1e-12)
    np.testing.assert_allclose(sample.sample_mean(), summary.mean.values, atol=1e-12)
