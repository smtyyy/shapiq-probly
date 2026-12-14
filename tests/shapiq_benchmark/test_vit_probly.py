"""Exercise the ViT, probly and benchmark public interfaces together without downloads."""

from __future__ import annotations

import numpy as np
import pytest

from shapiq import KernelSHAP, KernelSHAPIQ, get_explicit_subsets
from shapiq_benchmark import Benchmark, run
from shapiq_games.probly import ProblyGame, ProblyPredictor
from shapiq_games.vision import ViTRegionEncoder

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("probly")

from probly.representer import representer  # noqa: E402
from probly.transformation import cast  # noqa: E402


def test_vit_probly_masking_games_can_be_benchmarked_directly() -> None:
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
        heads = [torch.nn.Linear(16, 3).double().eval() for _ in range(3)]
    processor = transformers.ViTImageProcessor(size={"height": 16, "width": 16})
    encoder = ViTRegionEncoder(backbone, processor, batch_size=4)
    image = np.random.default_rng(21).integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    coalitions = get_explicit_subsets(4, list(range(5)))
    ensemble = representer(
        [cast(head, predictor_type="logit_classifier") for head in heads], sample_axis=0
    )
    full_scores = []

    for bound in (
        encoder.bind(image, grid=(2, 2), fill="blur"),
        encoder.bind(image, grid=(2, 2), mask_strategy="mask"),
        encoder.bind(image, grid=(2, 2), mask_strategy="remove"),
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

        predictor = ProblyPredictor(ensemble, preprocess=feature_lookup, class_index=1)
        game = ProblyGame(4, predictor, normalize=False)
        views = {
            name: game.for_output(name)
            for name in ("probability", "total", "aleatoric", "epistemic")
        }
        scores = {name: view(coalitions) for name, view in views.items()}
        np.testing.assert_allclose(scores["total"], scores["aleatoric"] + scores["epistemic"])
        with torch.no_grad():
            head_probs = [torch.softmax(head(feature_lookup(coalitions)), dim=1) for head in heads]
        probabilities = torch.stack(head_probs).numpy()
        mean = probabilities.mean(axis=0)
        total = -(mean * np.log(mean)).sum(axis=-1)
        aleatoric = -(probabilities * np.log(probabilities)).sum(axis=-1).mean(axis=0)
        np.testing.assert_allclose(scores["probability"], mean[:, 1], atol=1e-12)
        np.testing.assert_allclose(scores["total"], total, atol=1e-12)
        np.testing.assert_allclose(scores["aleatoric"], aleatoric, atol=1e-12)
        np.testing.assert_allclose(scores["epistemic"], total - aleatoric, atol=1e-12)
        full_scores.append([score[-1] for score in scores.values()])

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
