"""Identity, shared computation and independent baselines for member games."""

from __future__ import annotations

import numpy as np
import pytest

from shapiq_games.probly import ImageProblyGame, ProblyGame, ProblyPredictor

pytest.importorskip("probly")
from probly.representation.distribution import create_categorical_distribution
from probly.representation.sample import create_sample


@pytest.mark.parametrize("image", [False, True])
@pytest.mark.parametrize("normalize", [False, True])
def test_member_views_share_scalar_cache_and_keep_their_baselines(image, normalize):
    calls = []

    def represent(rows):
        calls.append(rows.copy())
        selected = rows[:, 0].astype(float)
        return create_sample(
            [
                create_categorical_distribution(np.column_stack([p, 1 - p]))
                for p in (0.25 + 0.5 * selected, 0.75 - 0.5 * selected)
            ],
            sample_axis=0,
        )

    predictor = ProblyPredictor(
        represent,
        class_index=0,
        member_ids=("A", "B"),
        preprocess=(lambda batch: batch[:, 0, :, 0] > 0) if image else None,
    )
    if image:
        game = ImageProblyGame(
            np.ones((1, 2, 3), dtype=np.uint8),
            predictor,
            regions=np.array([[0, 1]]),
            fill="black",
            normalize=normalize,
        )
    else:
        game = ProblyGame(2, predictor, normalize=normalize)
    rows = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=bool)
    a = game.for_output("probability", member="A")
    b = a.for_output("probability", member="B")
    assert a.empty_value == 0.25
    assert b.empty_value == 0.75
    np.testing.assert_allclose(a(rows), np.array([0.25, 0.75, 0.25, 0.75]) - 0.25 * normalize)
    np.testing.assert_allclose((a(rows) + b(rows)) / 2, game.for_output("probability")(rows))
    np.testing.assert_allclose(
        game.for_output("entropy", member="A")(rows), game.for_output("aleatoric")(rows)
    )
    assert len(calls) == 4
    a.clear_cache()
    np.testing.assert_array_equal(a(rows[::-1])[::-1], a(rows))
    # RegionGame retains its empty value independently of the shared cache.
    assert len(calls) == (7 if image else 8)


def test_invalid_member_selection_fails_before_additional_inference():
    def represent(batch):
        return create_sample([create_categorical_distribution(np.full((len(batch), 2), 0.5))])

    game = ProblyGame(2, ProblyPredictor(represent, member_ids=("A",)))
    with pytest.raises(ValueError, match="Unknown member"):
        game.for_output("entropy", member="B")
    with pytest.raises(ValueError, match="class_index"):
        game.for_output("probability", member="A")
    with pytest.raises(ValueError, match="member output"):
        game.for_output("epistemic", member="A")
