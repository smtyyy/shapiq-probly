"""Shared scalar games work with the same benchmark and budget as a standalone table."""

from __future__ import annotations

import numpy as np
import pytest

from shapiq import Game, KernelSHAP
from shapiq_benchmark import Benchmark
from shapiq_benchmark.computers import BruteForceComputer
from shapiq_games.outputs import GameOutputs
from shapiq_games.vision import image_outputs


def _scores(masks: np.ndarray) -> dict[str, np.ndarray]:
    value = masks @ np.array([1, 2, 3]) + 2 * masks[:, 0] * masks[:, 1]
    return {"score": value, "twice": 5 + 2 * value}


@pytest.mark.parametrize("image", [True, False])
def test_benchmark_and_budgeted_approximator_match_a_standalone_game(
    monkeypatch, tmp_path, *, image
):
    monkeypatch.setenv("SHAPIQ_DATA_DIR", str(tmp_path))
    if image:
        source = image_outputs(
            np.ones((1, 3, 3), dtype=np.uint8),
            lambda images: _scores(images[:, 0, :, 0]),
            regions=np.array([[0, 1, 2]]),
            fill="black",
            normalize=False,
        )
    else:
        source = GameOutputs(3, _scores, normalize=False)
    table = {(): 0, (0,): 1, (1,): 2, (2,): 3, (0, 1): 5, (0, 2): 4, (1, 2): 5, (0, 1, 2): 8}

    for name, scale, baseline in (("score", 1, 0), ("twice", 2, 5)):
        game = source.for_output(name)
        benchmark = Benchmark(game)
        assert isinstance(benchmark.computer, BruteForceComputer)
        assert benchmark.setup is None and benchmark.key is None

        exact = benchmark.exact_values("SV", 1)
        assert exact.baseline_value == baseline
        # The bonus for players 0 and 1 is split equally between them.
        np.testing.assert_allclose(
            exact.get_n_order_values(1), scale * np.array([2, 3, 3]), rtol=0, atol=1e-12
        )
        pair = benchmark.exact_values("SII", 2)
        assert pair[(0, 1)] == pytest.approx(scale * 2, abs=1e-12)

        independent = Game(3, normalize=False)
        independent.game_values = {key: baseline + scale * value for key, value in table.items()}
        expected = KernelSHAP(n=3, random_state=4).approximate(6, independent)
        result = KernelSHAP(n=3, random_state=4).approximate(6, game)
        assert result.baseline_value == expected.baseline_value
        assert result.dict_values == pytest.approx(expected.dict_values, abs=1e-12)
    assert not list(tmp_path.iterdir())
