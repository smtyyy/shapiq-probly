"""A shared coalition must identify the same finite set of CPU dropout draws."""

from __future__ import annotations

import numpy as np
import pytest

from shapiq_games.outputs import GameOutputs
from shapiq_games.probly import ProblyPredictor, torch_cpu_context

torch = pytest.importorskip("torch")
pytest.importorskip("probly")

from probly.representer import Sampler  # noqa: E402
from probly.transformation import cast  # noqa: E402

_DRAW_IDS = tuple(f"draw-{i}" for i in range(12))
_MASKS = (np.arange(8)[:, None] & [1, 2, 4]) != 0
_SEED = 17


def _dropout(dtype):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        head = (
            torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Dropout(0.5), torch.nn.Linear(8, 2))
            .to(dtype=dtype)
            .eval()
        )
    sampler = Sampler(
        cast(head, predictor_type="logit_classifier"), num_samples=len(_DRAW_IDS), sample_axis=0
    )
    predictor = ProblyPredictor(
        sampler,
        preprocess=lambda rows: torch.as_tensor(rows, dtype=dtype),
        class_index=1,
        member_ids=_DRAW_IDS,
        evaluation_context=torch_cpu_context(head),
        random_state=_SEED,
    )
    return head, predictor


def _draw_probabilities(head):
    """Run the native head directly, replaying the same random stream for each mask."""
    outputs = []
    head[1].train()
    try:
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            for mask in _MASKS:
                torch.random.default_generator.manual_seed(_SEED)
                row = torch.as_tensor(mask[None], dtype=torch.float64)
                logits = torch.cat([head(row) for _ in _DRAW_IDS])
                outputs.append(torch.softmax(logits, dim=-1))
    finally:
        head.eval()
    return torch.stack(outputs, dim=1).numpy()


@pytest.mark.parametrize("shared", [False, True])
def test_overlapping_queries_count_batches_masks_and_model_draws(*, shared):
    head, predictor = _dropout(torch.float64)
    batches = []
    forwards = []
    targets = ("epistemic", "aleatoric")

    def evaluate(masks):
        batches.append(masks.copy())
        return predictor.evaluate_outputs(masks, outputs=targets)

    def record_forward(module, inputs, output):
        forwards.append(inputs[0].shape)

    first = GameOutputs(3, evaluate, outputs=targets, normalize=False)
    second = first if shared else GameOutputs(3, evaluate, outputs=targets, normalize=False)
    with head.register_forward_hook(record_forward):
        assert not batches
        eu = first.for_output("epistemic")
        au = second.for_output("aleatoric")
        assert len(batches) == (1 if shared else 2)
        for batch in batches:
            np.testing.assert_array_equal(batch, _MASKS[[0, 7]])
        assert len(forwards) == (24 if shared else 48)
        batches.clear()
        forwards.clear()

        # A, B, B followed by B, C. Only the shared source already has B on the second call.
        disagreement = eu(_MASKS[[1, 2, 2]])
        uncertainty = au(_MASKS[[2, 4]])
        assert len(batches) == 2
        np.testing.assert_array_equal(batches[0], _MASKS[[1, 2]])
        np.testing.assert_array_equal(batches[1], _MASKS[[4]] if shared else _MASKS[[2, 4]])
        assert forwards == [(1, 3)] * (36 if shared else 48)

    p = _draw_probabilities(head)
    mean = p.mean(axis=0)
    total = -(mean * np.log(mean)).sum(axis=-1)
    aleatoric = -(p * np.log(p)).sum(axis=-1).mean(axis=0)
    np.testing.assert_allclose(disagreement, (total - aleatoric)[[1, 2, 2]], atol=1e-12, rtol=0)
    np.testing.assert_allclose(uncertainty, aleatoric[[2, 4]], atol=1e-12, rtol=0)


def test_draw_ids_match_native_probabilities_and_entropies_across_queries():
    head, predictor = _dropout(torch.float64)
    p = _draw_probabilities(head)
    assert np.ptp(p[..., 1], axis=0).max() > 0
    games = GameOutputs(3, predictor.evaluate_outputs, cache_size=8, normalize=False)
    order = np.array([3, 5, 0, 3, 6, 2, 1, 7, 4])
    for name, reference, aggregate in (
        ("probability", p[..., 1], "probability"),
        ("entropy", -(p * np.log(p)).sum(axis=-1), "aleatoric"),
    ):
        for member, scores in zip(_DRAW_IDS, reference, strict=True):
            view = games.for_output(predictor.output_key(name, member=member))
            split = np.concatenate([view(_MASKS[order[:3]]), view(_MASKS[order[3:]])])
            np.testing.assert_allclose(split, scores[order], atol=1e-12, rtol=0)
            np.testing.assert_array_equal(view(_MASKS)[order], split)
        mean = games.for_output(aggregate)(_MASKS)
        np.testing.assert_allclose(mean, reference.mean(axis=0), atol=1e-12, rtol=0)
        games.clear_cache()


@pytest.mark.parametrize("cache_size", [0, 1, 8])
def test_cpu_autocast_and_eviction_cannot_change_centered_dropout_scores(cache_size):
    # Float32 linear layers are eligible for CPU autocasting to bfloat16.
    _, predictor = _dropout(torch.float32)
    games = GameOutputs(3, predictor.evaluate_outputs, cache_size=cache_size)
    game = games.for_output("epistemic")
    expected = game(_MASKS)
    assert expected[0] == 0
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        np.testing.assert_array_equal(game(_MASKS[::-1])[::-1], expected)
        games.clear_cache()
        np.testing.assert_array_equal(game(_MASKS), expected)
        assert torch.is_autocast_enabled("cpu")
    np.testing.assert_array_equal(game(_MASKS), expected)
    games.clear_cache()
    np.testing.assert_array_equal(game(_MASKS), expected)
