"""Benchmark shared ViT region games against a table built from the native Torch heads."""

from __future__ import annotations

import numpy as np
import pytest

from shapiq import Game, KernelSHAP, KernelSHAPIQ, get_explicit_subsets
from shapiq.utils import transform_array_to_coalitions
from shapiq_benchmark import Benchmark, run
from shapiq_games.probly import ProblyPredictor, torch_cpu_context
from shapiq_games.vision import ViTRegionEncoder, image_outputs

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("probly")

from probly.representer import Sampler, representer  # noqa: E402
from probly.transformation import cast  # noqa: E402

# Cache hits can change a mask's position in a padded float32 encoder batch.
_ENCODER_ATOL = float(np.finfo(np.float32).eps)
_IMAGE = np.random.default_rng(21).integers(0, 256, (16, 16, 3), dtype=np.uint8)
_MASKS = get_explicit_subsets(4, list(range(5)))
_MEMBERS = ("A", "B", "C")


@pytest.fixture
def tiny_encoder() -> ViTRegionEncoder:
    config = transformers.ViTConfig(
        image_size=16,
        patch_size=4,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(12)
        backbone = transformers.ViTModel(config, add_pooling_layer=False)
    processor = transformers.ViTImageProcessor(size={"height": 16, "width": 16})
    return ViTRegionEncoder(backbone, processor, batch_size=4)


def _head_inputs(features):
    return torch.as_tensor(features, dtype=torch.float64)


def _check_exact_values(game, expected):
    table = Game(4, normalize=False)
    table.game_values = dict(zip(transform_array_to_coalitions(_MASKS), expected, strict=True))
    delta = float(np.max(np.abs(game(_MASKS) - expected)))
    assert delta <= _ENCODER_ATOL
    for index, order in (("SV", 1), ("k-SII", 2)):
        reference = Benchmark(table).exact_values(index, order)
        actual = Benchmark(game).exact_values(index, order)
        assert actual.baseline_value == pytest.approx(expected[0], abs=1e-12 + delta)
        # A first difference has two terms. Each k-SII singleton also subtracts half
        # of three pair terms, each of which is a four-term difference.
        propagated = (2 if order == 1 else 2 + 3 * 4 / 2) * delta
        assert actual.dict_values == pytest.approx(
            reference.dict_values, abs=1e-12 + propagated, rel=0
        )


def test_vit_ensemble_games_match_native_heads_for_all_interventions(tiny_encoder):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(8)
        heads = [torch.nn.Linear(16, 3).double().eval() for _ in _MEMBERS]
    ensemble = representer(
        [cast(head, predictor_type="logit_classifier") for head in heads], sample_axis=0
    )
    predictor = ProblyPredictor(
        ensemble, preprocess=_head_inputs, class_index=1, member_ids=_MEMBERS
    )
    full_scores = []
    calls = []

    def count_forward(module, inputs, output):
        calls.append(len(inputs[0]))

    for bound in (
        tiny_encoder.bind(_IMAGE, grid=(2, 2), fill="blur"),
        tiny_encoder.bind(_IMAGE, grid=(2, 2), mask_strategy="mask"),
        tiny_encoder.bind(_IMAGE, grid=(2, 2), mask_strategy="remove"),
    ):
        features = _head_inputs(bound(_MASKS))
        with torch.no_grad():
            p = torch.stack([head(features).softmax(dim=-1) for head in heads]).numpy()
        mean = p.mean(axis=0)
        total = -(mean * np.log(mean)).sum(axis=-1)
        entropies = -(p * np.log(p)).sum(axis=-1)
        aleatoric = entropies.mean(axis=0)
        expected = {
            "probability": mean[:, 1],
            "total": total,
            "aleatoric": aleatoric,
            "epistemic": total - aleatoric,
        }
        source = image_outputs(bound, predictor.evaluate_outputs, normalize=False)
        calls.clear()
        with heads[0].register_forward_hook(count_forward):
            views = {name: source.for_output(name) for name in expected}
            assert calls == [1, 1]
            for name, view in views.items():
                _check_exact_values(view, expected[name])
            full_scores.append([game.original_model_output for game in views.values()])
            for i, member in enumerate(_MEMBERS):
                for name, scores in (("probability", p[i, :, 1]), ("entropy", entropies[i])):
                    view = source.for_output(predictor.output_key(name, member=member))
                    np.testing.assert_allclose(view(_MASKS), scores, rtol=0, atol=_ENCODER_ATOL)
            benchmark = Benchmark(views["epistemic"])
            for method, index, order in ((KernelSHAP, "SV", 1), (KernelSHAPIQ, "k-SII", 2)):
                results = run(benchmark, [method], [len(_MASKS)], index=index, order=order)
                assert results["status"].tolist() == ["ok"]
                assert results["mse"].iloc[0] < 1e-12
            assert calls == [1] * len(_MASKS)

    np.testing.assert_allclose(full_scores, [full_scores[0]] * 3, rtol=0, atol=_ENCODER_ATOL)


def test_token_removal_preserves_dropout_draws_and_centered_scores(tiny_encoder):
    bound = tiny_encoder.bind(_IMAGE, grid=(2, 2), mask_strategy="remove")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(4)
        head = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(16, 3)).double().eval()
    sampler = Sampler(
        cast(head, predictor_type="logit_classifier"), num_samples=len(_MEMBERS), sample_axis=0
    )
    predictor = ProblyPredictor(
        sampler,
        preprocess=_head_inputs,
        member_ids=_MEMBERS,
        class_index=1,
        evaluation_context=torch_cpu_context(head),
        random_state=71,
    )
    expected = predictor.evaluate_outputs(bound(_MASKS))
    draws = np.stack([expected[predictor.output_key("probability", member=m)] for m in _MEMBERS])
    assert np.ptp(draws, axis=0).max() > _ENCODER_ATOL
    source = image_outputs(bound, predictor.evaluate_outputs, cache_size=2)
    order = np.random.default_rng(5).permutation(len(_MASKS))
    for member in _MEMBERS:
        for name in ("probability", "entropy"):
            key = predictor.output_key(name, member=member)
            view = source.for_output(key)
            raw = expected[key]
            assert view.empty_value == pytest.approx(raw[0], abs=_ENCODER_ATOL)
            assert view.original_model_output == pytest.approx(raw[-1], abs=_ENCODER_ATOL)
            source.clear_cache()
            split = np.concatenate([view(_MASKS[rows]) for rows in np.array_split(order, 3)])
            np.testing.assert_allclose(split, raw[order] - raw[0], rtol=0, atol=_ENCODER_ATOL)
            np.testing.assert_allclose(view(_MASKS), raw - raw[0], rtol=0, atol=_ENCODER_ATOL)
