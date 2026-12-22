"""Exercise the ViT, probly and benchmark public interfaces together without downloads."""

from __future__ import annotations

import numpy as np
import pytest

from shapiq import KernelSHAP, KernelSHAPIQ, get_explicit_subsets
from shapiq_benchmark import Benchmark, run
from shapiq_games.probly import ImageProblyGame, ProblyGame, ProblyPredictor, torch_cpu_context
from shapiq_games.vision import ViTRegionEncoder

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("probly")

from probly.representer import Sampler, representer  # noqa: E402
from probly.transformation import cast  # noqa: E402

# Caching changes the row position in padded float32 ViT batches across encoder calls.
_ENCODER_ATOL = float(np.finfo(np.float32).eps)


@pytest.fixture
def tiny_encoder() -> ViTRegionEncoder:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(12)
        backbone = transformers.ViTModel(
            transformers.ViTConfig(
                image_size=16,
                patch_size=4,
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
            ),
            add_pooling_layer=False,
        )
    processor = transformers.ViTImageProcessor(size={"height": 16, "width": 16})
    return ViTRegionEncoder(backbone, processor, batch_size=4)


def _logit_classifier(head: torch.nn.Module) -> torch.nn.Module:
    # probly's transformation decorator adds predictor_type at runtime.
    return cast(head, predictor_type="logit_classifier")  # ty: ignore[unknown-argument]


def _head_inputs(features: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(features, dtype=torch.float64)


def test_vit_probly_masking_games_can_be_benchmarked_directly(
    tiny_encoder: ViTRegionEncoder,
) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(8)
        heads = [torch.nn.Linear(16, 3).double().eval() for _ in range(3)]
    image = np.random.default_rng(21).integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    coalitions = get_explicit_subsets(4, list(range(5)))
    ensemble = representer([_logit_classifier(head) for head in heads], sample_axis=0)
    full_scores = []

    for bound in (
        tiny_encoder.bind(image, grid=(2, 2), fill="blur"),
        tiny_encoder.bind(image, grid=(2, 2), mask_strategy="mask"),
        tiny_encoder.bind(image, grid=(2, 2), mask_strategy="remove"),
    ):
        features = bound(coalitions)
        features_by_mask = {
            row.tobytes(): values for row, values in zip(coalitions, features, strict=True)
        }

        def feature_lookup(
            rows: np.ndarray, table: dict[bytes, np.ndarray] = features_by_mask
        ) -> torch.Tensor:
            return torch.tensor(
                np.stack([table[row.tobytes()] for row in rows]), dtype=torch.float64
            )

        table = ProblyGame(
            4, ProblyPredictor(ensemble, preprocess=feature_lookup, class_index=1), normalize=False
        )
        member_ids = ("A", "B", "C")
        predictor = ProblyPredictor(
            ensemble, preprocess=_head_inputs, class_index=1, member_ids=member_ids
        )
        game = ImageProblyGame.from_features(bound, predictor, normalize=False)
        views = {
            name: game.for_output(name)
            for name in ("probability", "total", "aleatoric", "epistemic")
        }
        scores = {name: view(coalitions) for name, view in views.items()}
        np.testing.assert_allclose(
            scores["total"], scores["aleatoric"] + scores["epistemic"], rtol=0, atol=1e-12
        )
        with torch.no_grad():
            head_probs = [torch.softmax(head(feature_lookup(coalitions)), dim=1) for head in heads]
        probabilities = torch.stack(head_probs).numpy()
        mean = probabilities.mean(axis=0)
        total = -(mean * np.log(mean)).sum(axis=-1)
        aleatoric = -(probabilities * np.log(probabilities)).sum(axis=-1).mean(axis=0)
        expected_scores = {
            "probability": mean[:, 1],
            "total": total,
            "aleatoric": aleatoric,
            "epistemic": total - aleatoric,
        }
        full_scores.append([score[-1] for score in scores.values()])

        for member, probabilities_by_row in zip(member_ids, probabilities, strict=True):
            member_entropy = -(probabilities_by_row * np.log(probabilities_by_row)).sum(axis=-1)
            np.testing.assert_allclose(
                game.for_output("probability", member=member)(coalitions),
                probabilities_by_row[:, 1],
                rtol=0,
                atol=_ENCODER_ATOL,
            )
            np.testing.assert_allclose(
                game.for_output("entropy", member=member)(coalitions),
                member_entropy,
                rtol=0,
                atol=_ENCODER_ATOL,
            )

        for name, view in views.items():
            saved = table.for_output(name)
            saved_scores = saved(coalitions)
            np.testing.assert_allclose(saved_scores, expected_scores[name], rtol=0, atol=1e-12)
            np.testing.assert_allclose(scores[name], saved_scores, rtol=0, atol=_ENCODER_ATOL)
            score_delta = float(np.max(np.abs(scores[name] - saved_scores)))
            for index, order in (("SV", 1), ("k-SII", 2)):
                expected = Benchmark(saved).exact_values(index, order)
                actual = Benchmark(view).exact_values(index, order)
                assert actual.baseline_value == expected.baseline_value
                # Bound the propagated error by the terms in a first or second difference.
                assert actual.dict_values == pytest.approx(
                    expected.dict_values, rel=0, abs=1e-12 + 2**order * score_delta
                )

        benchmark = Benchmark(views["epistemic"])
        exact = benchmark.exact_values("SV", 1)
        np.testing.assert_allclose(exact.baseline_value, scores["epistemic"][0])
        expected_difference = scores["epistemic"][-1] - scores["epistemic"][0]
        np.testing.assert_allclose(
            sum(exact[(player,)] for player in range(4)), expected_difference
        )
        for approximator, index, order in ((KernelSHAP, "SV", 1), (KernelSHAPIQ, "k-SII", 2)):
            results = run(benchmark, [approximator], [len(coalitions)], index=index, order=order)
            assert results["status"].tolist() == ["ok"]
            assert results["mse"].iloc[0] < 1e-12

    np.testing.assert_allclose(
        full_scores, [full_scores[0]] * len(full_scores), atol=1e-8, rtol=1e-6
    )


def test_feature_batching_preserves_dropout_draws_and_centered_views(
    tiny_encoder: ViTRegionEncoder,
) -> None:
    image = np.random.default_rng(42).integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    bound = tiny_encoder.bind(image, grid=(2, 2), mask_strategy="remove")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(4)
        head = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(16, 3)).double().eval()
    members = ("a", "b", "c")
    sampler = Sampler(_logit_classifier(head), num_samples=len(members), sample_axis=0)
    predictor = ProblyPredictor(
        sampler,
        preprocess=_head_inputs,
        member_ids=members,
        class_index=1,
        evaluation_context=torch_cpu_context(head),
        random_state=71,
    )
    masks = get_explicit_subsets(4, list(range(5)))
    features = bound(masks)
    scores = predictor.evaluate_outputs(features)
    draws = np.stack([scores[predictor.output_key("probability", member=m)] for m in members])
    assert np.ptp(draws, axis=0).max() > _ENCODER_ATOL
    game = ImageProblyGame.from_features(bound, predictor, cache_size=2)
    order = np.random.default_rng(5).permutation(len(masks))
    reordered = predictor.evaluate_outputs(features[order])
    for member in members:
        for output in ("probability", "entropy"):
            key = predictor.output_key(output, member=member)
            expected = scores[key]
            np.testing.assert_array_equal(reordered[key], expected[order])
            view = game.for_output(output, member=member)
            assert view.empty_value == expected[0]
            assert view.original_model_output == expected[-1]
            view.clear_cache()
            split = np.concatenate([view(masks[rows]) for rows in np.array_split(order, 3)])
            np.testing.assert_allclose(
                split, expected[order] - expected[0], rtol=0, atol=_ENCODER_ATOL
            )
            np.testing.assert_allclose(
                view(masks), expected - expected[0], rtol=0, atol=_ENCODER_ATOL
            )
