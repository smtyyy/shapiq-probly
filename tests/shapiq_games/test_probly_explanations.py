"""Integration checks of scalar games and the independent explanation summary."""

from __future__ import annotations

import numpy as np
import pytest

from shapiq import ExactComputer
from shapiq.probly import summarize_explanations
from shapiq_games.probly import ProblyGame, ProblyPredictor

pytest.importorskip("probly")
from probly.representation.distribution import create_categorical_distribution
from probly.representation.sample import create_sample


@pytest.mark.parametrize(("index", "order"), [("SV", 1), ("k-SII", 2)])
@pytest.mark.parametrize(
    ("name", "target"), [("probability", "probability"), ("entropy", "aleatoric")]
)
def test_linearity_including_empty_and_all_pair_terms(index, order, name, target):
    def represent(rows):
        x, y = rows.T
        predictions = (0.25 + 0.4 * x, 0.6 - 0.3 * y + 0.2 * (x & y))
        return create_sample(
            [create_categorical_distribution(np.column_stack([1 - p, p])) for p in predictions],
            sample_axis=0,
        )

    members = ("a", "b")
    game = ProblyGame(
        2, ProblyPredictor(represent, member_ids=members, class_index=1), normalize=False
    )
    summary = summarize_explanations(
        {
            member: ExactComputer(game.for_output(name, member=member))(index=index, order=order)
            for member in members
        },
        implicit_zeros=True,
    )
    reference = ExactComputer(game.for_output(target))(index=index, order=order)
    assert summary.mean.baseline_value == pytest.approx(reference.baseline_value)
    for key, value in summary.mean.dict_values.items():
        assert value == pytest.approx(reference[key], abs=1e-12)


def test_constant_uncertainty_can_hide_opposing_explanations():
    def represent(rows):
        a, b = rows.T
        p = 0.2 + 0.6 * (a & ~b)
        return create_sample(
            [create_categorical_distribution(np.column_stack([v, 1 - v])) for v in (p, 1 - p)],
            sample_axis=0,
        )

    ids = ("a", "b")
    game = ProblyGame(2, ProblyPredictor(represent, member_ids=ids, class_index=0), normalize=False)
    for output in ("total", "aleatoric", "epistemic", "probability"):
        computer = ExactComputer(game.for_output(output))
        for index, order in (("SV", 1), ("k-SII", 2)):
            scores = computer(index=index, order=order)
            assert all(abs(v) < 1e-12 for term, v in scores.dict_values.items() if term)
    for index, order, term, spread in (("SV", 1, (0,), 0.3), ("k-SII", 2, (0, 1), 0.6)):
        summary = summarize_explanations(
            {
                model: ExactComputer(game.for_output("probability", member=model))(
                    index=index, order=order
                )
                for model in ids
            }
        )
        assert summary.std[term] == pytest.approx(spread)


def test_nonzero_mean_and_spread_of_two_players_and_their_interaction():
    # Columns are empty, B, A, and both. The member interactions are 0.3 and 0.1.
    table = np.array([[0.1, 0.2, 0.5, 0.9], [0.3, 0.4, 0.5, 0.7]])

    def represent(rows):
        return create_sample(
            [
                create_categorical_distribution(np.column_stack([1 - p, p]))
                for p in table[:, rows @ np.array([2, 1])]
            ],
            sample_axis=0,
        )

    members = ("a", "b")
    game = ProblyGame(
        2, ProblyPredictor(represent, member_ids=members, class_index=1), normalize=False
    )
    computers = {
        model: ExactComputer(game.for_output("probability", member=model)) for model in members
    }
    singles = summarize_explanations(
        {name: computer(index="SV", order=1) for name, computer in computers.items()}
    )
    pairs = summarize_explanations(
        {name: computer(index="k-SII", order=2) for name, computer in computers.items()}
    )
    assert singles.mean.baseline_value == pytest.approx(0.2)
    assert singles.mean[(0,)] == pytest.approx(0.4)
    assert singles.std[(0,)] == pytest.approx(0.15)
    assert singles.mean[(1,)] == pytest.approx(0.2)
    assert singles.std[(1,)] == pytest.approx(0.05)
    assert pairs.mean[(0, 1)] == pytest.approx(0.2)
    assert pairs.std[(0, 1)] == pytest.approx(0.1)
