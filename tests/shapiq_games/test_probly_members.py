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
