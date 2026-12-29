"""Shared games for aggregate and individual predictions of a fixed ensemble."""

from __future__ import annotations

from functools import partial
from itertools import combinations, permutations

import numpy as np
import pytest

from shapiq import ExactComputer
from shapiq_games.outputs import GameOutputs
from shapiq_games.probly import ProblyPredictor
from shapiq_games.vision import image_outputs

pytest.importorskip("probly")
from probly.representation.distribution import create_categorical_distribution
from probly.representation.sample import create_sample


def _sample(probabilities):
    return create_sample(
        [create_categorical_distribution(np.column_stack([1 - p, p])) for p in probabilities],
        sample_axis=-1,
    )


def _entropy(p):
    # All probabilities in the two tables are strictly between zero and one.
    return -p * np.log(p) - (1 - p) * np.log(1 - p)


def _permutation_values(table):
    """Average marginal contributions over the six orders of three players."""
    result = np.zeros(3)
    for order in permutations(range(3)):
        mask = 0
        for player in order:
            following = mask | (1 << player)
            result[player] += table[following] - table[mask]
            mask = following
    return result / 6


def test_three_player_entropy_terms_match_the_full_distribution_table():
    def represent(rows):
        x, y, z = rows.T
        return _sample((0.1 + 0.15 * x + 0.05 * y, 0.85 - 0.2 * x - 0.1 * z))

    # Binary mask order, with x in the least significant bit.
    p = np.array(
        [
            [0.10, 0.25, 0.15, 0.30, 0.10, 0.25, 0.15, 0.30],
            [0.85, 0.65, 0.85, 0.65, 0.75, 0.55, 0.75, 0.55],
        ]
    )
    total = _entropy(p.mean(axis=0))
    aleatoric = _entropy(p).mean(axis=0)
    expected = {"total": total, "aleatoric": aleatoric, "epistemic": total - aleatoric}
    predictor = ProblyPredictor(represent, class_index=1)
    names = tuple(expected)
    evaluate = partial(predictor.evaluate_outputs, outputs=names)
    games = GameOutputs(3, evaluate, outputs=names, normalize=False)
    masks = (np.arange(8)[:, None] & [1, 2, 4]) != 0
    terms = {}
    with pytest.raises(ValueError, match="unavailable"):
        games.for_output("probability")
    for name, table in expected.items():
        game = games.for_output(name)
        np.testing.assert_allclose(game(masks), table, atol=1e-12, rtol=0)
        computer = ExactComputer(game)
        values = computer(index="SV", order=1)
        singles = values.get_n_order_values(1)
        np.testing.assert_allclose(singles, _permutation_values(table), atol=1e-12, rtol=0)
        assert values.baseline_value + sum(singles) == pytest.approx(table[-1], abs=1e-12)
        interactions = computer(index="SII", order=2)
        pairs = []
        for i, j in combinations(range(3), 2):
            x, y = 1 << i, 1 << j
            z = 7 - x - y
            # SII averages the mixed difference without and with the third player.
            without = table[x + y] - table[x] - table[y] + table[0]
            with_third = table[7] - table[x + z] - table[y + z] + table[z]
            pairs.append(interactions[i, j])
            assert pairs[-1] == pytest.approx((without + with_third) / 2, abs=1e-12)
        terms[name] = np.r_[values.baseline_value, singles, pairs]
    np.testing.assert_allclose(
        terms["total"], terms["aleatoric"] + terms["epistemic"], atol=1e-12, rtol=0
    )


def _two_player_terms(game):
    computer = ExactComputer(game)
    sv = computer(index="SV", order=1)
    pairs = computer(index="k-SII", order=2)
    return np.array(
        [sv.baseline_value, sv[(0,)], sv[(1,)], pairs[(0,)], pairs[(1,)], pairs[(0, 1)]]
    )


@pytest.mark.parametrize("image", [False, True])
@pytest.mark.parametrize("normalize", [False, True])
def test_opposing_member_games_keep_their_own_baselines_and_share_scores(*, image, normalize):
    calls = []

    def represent(rows):
        calls.extend(rows.copy())
        x, y = rows.T
        first = 0.2 + 0.6 * (x & ~y)
        return _sample((first, 1 - first))

    members = ("left", "right")
    predictor = ProblyPredictor(
        represent,
        class_index=1,
        member_ids=members,
        preprocess=(lambda batch: batch[:, 0, :, 0] > 0) if image else None,
    )
    if image:
        games = image_outputs(
            np.ones((1, 2, 3), dtype=np.uint8),
            predictor.evaluate_outputs,
            regions=np.array([[0, 1]]),
            fill="black",
            normalize=normalize,
        )
    else:
        games = GameOutputs(2, predictor.evaluate_outputs, normalize=normalize)

    masks = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=bool)
    first, second = [
        games.for_output(predictor.output_key("probability", member=member)) for member in members
    ]
    assert first.empty_value == pytest.approx(0.2)
    assert second.empty_value == pytest.approx(0.8)
    assert len(calls) == 2
    table = np.array([0.2, 0.8, 0.2, 0.2])
    expected = table - normalize * table[0]
    np.testing.assert_allclose(first(masks), expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(second(masks), (1 - table) - normalize * 0.8, atol=1e-12, rtol=0)
    # SV splits the interaction equally. The k-SII singletons retain the standalone effects.
    for game, sign in ((first, 1), (second, -1)):
        baseline = 0.0 if normalize else game.empty_value
        np.testing.assert_allclose(
            _two_player_terms(game),
            [baseline, sign * 0.3, -sign * 0.3, sign * 0.6, 0, -sign * 0.6],
            atol=1e-12,
            rtol=0,
        )
    for name in ("probability", "total", "aleatoric", "epistemic"):
        aggregate = games.for_output(name)
        np.testing.assert_allclose(_two_player_terms(aggregate)[1:], 0, atol=1e-12, rtol=0)

    assert len(calls) == 4
    games.clear_cache()
    np.testing.assert_allclose(first(masks[::-1]), expected[::-1], atol=1e-12, rtol=0)
    # Region games answer the empty coalition from their stored baseline after a clear.
    assert len(calls) == (7 if image else 8)


def test_mean_member_terms_give_probability_and_aleatoric_explanations():
    # Columns are empty, x, y and both. The two probability interactions are 0.3 and 0.1.
    table = np.array([[0.1, 0.5, 0.2, 0.9], [0.3, 0.5, 0.4, 0.7]])
    members = ("A", "B")
    predictor = ProblyPredictor(
        lambda rows: _sample(table[:, rows @ np.array([1, 2])]),
        member_ids=members,
        class_index=1,
    )
    games = GameOutputs(2, predictor.evaluate_outputs, normalize=False)
    for name, aggregate in (("probability", "probability"), ("entropy", "aleatoric")):
        keys = [predictor.output_key(name, member=member) for member in members]
        terms = np.stack([_two_player_terms(games.for_output(key)) for key in keys])
        target = _two_player_terms(games.for_output(aggregate))
        np.testing.assert_allclose(terms.mean(axis=0), target, atol=1e-12, rtol=0)
        if name == "probability":
            np.testing.assert_allclose(target, [0.2, 0.4, 0.2, 0.3, 0.1, 0.2], atol=1e-12, rtol=0)
            np.testing.assert_allclose(
                terms.std(axis=0), [0.1, 0.15, 0.05, 0.1, 0, 0.1], atol=1e-12, rtol=0
            )
