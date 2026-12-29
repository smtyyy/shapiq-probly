"""Reproduce the colour experiment on Oxford-IIIT Pet and two generated portraits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image
from probly.decider import categorical_from_mean
from probly.representer import representer
from sklearn.linear_model import LogisticRegression
from transformers import ViTImageProcessor, ViTModel

from shapiq import ExactComputer, Game
from shapiq.utils import transform_array_to_coalitions
from shapiq_games.probly import ProblyPredictor

if TYPE_CHECKING:
    from collections.abc import Iterator

    from probly.representer import Representer

ASSETS = Path(__file__).resolve().parents[1] / "assets"
COLOURS = np.array([[238, 171, 47], [37, 136, 221]], dtype=np.uint8)
INPUTS = ["cat-yellow", "cat-blue", "dog-yellow", "dog-blue"]
MASKS = np.array([[False, False], [False, True], [True, False], [True, True]])
HEADS = tuple(f"Head {i}" for i in range(1, 6))


def sample_ids(root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Draw alternating cat and dog IDs for training and held-out paired controls."""
    rng = np.random.default_rng(42)

    def draw(split: str, count: int, exclude: tuple[str, ...] = ()) -> np.ndarray:
        rows = (root / "annotations" / f"{split}.txt").read_text().splitlines()
        groups = [
            [
                name
                for name, _, label, _ in map(str.split, rows)
                if label == species and name not in exclude
            ]
            for species in ("1", "2")
        ]
        return np.column_stack([rng.choice(ids, count, replace=False) for ids in groups]).ravel()

    training = draw("trainval", 100)
    exploratory = draw("test", 40)
    control = draw("test", 50, tuple(exploratory))
    return training, control


def paired_images(root: Path, names: np.ndarray) -> Iterator[np.ndarray]:
    """Apply both backgrounds to each real photograph, then to the two portraits."""
    for name in names:
        with (
            Image.open(root / "images" / f"{name}.jpg") as image,
            Image.open(root / "annotations" / "trimaps" / f"{name}.png") as trimap,
        ):
            foreground = np.asarray(image.convert("RGB"))
            background = np.asarray(trimap) == 2
            if foreground.shape[:2] != background.shape or not background.any():
                msg = f"Invalid trimap for {name}."
                raise ValueError(msg)
            for colour in COLOURS:
                yield np.where(background[:, :, None], colour, foreground)
    for name in ("cat", "dog"):
        with Image.open(ASSETS / f"{name}.webp") as image:
            rgba = np.asarray(image.convert("RGBA"), dtype=float)
        alpha = rgba[:, :, 3:] / 255
        for colour in COLOURS:
            yield np.rint(rgba[:, :, :3] * alpha + colour * (1 - alpha)).astype(np.uint8)


@torch.inference_mode()
def extract_features(checkpoint: Path, images: Iterator[np.ndarray]) -> np.ndarray:
    """Collect block-nine patch means and final CLS vectors in the same forward pass."""
    from itertools import batched

    model = ViTModel.from_pretrained(checkpoint, add_pooling_layer=False).eval()
    processor = ViTImageProcessor.from_pretrained(checkpoint)
    batches = []
    for batch in batched(images, 4):
        inputs = processor(images=list(batch), return_tensors="pt")
        outputs = model(**inputs, output_hidden_states=True)
        patches = outputs.hidden_states[9][:, 1:].mean(dim=1)
        batches.append(torch.stack([patches, outputs.last_hidden_state[:, 0]], dim=1).numpy())
    features = np.concatenate(batches).astype(float)
    return features.reshape(-1, len(COLOURS), *features.shape[1:])


def fit_heads(training: np.ndarray, rate: int) -> Representer:
    """Fit one classifier per disjoint group and keep the head axis first."""
    models = []
    for group in np.split(training, len(HEADS)):
        rows = np.arange(len(group))
        labels = rows % 2
        matches = (len(group) // 2) * rate // 100
        colours = np.where(rows // 2 < matches, labels, 1 - labels)
        models.append(LogisticRegression(max_iter=1000).fit(group[rows, colours], labels))
    return representer(models, sample_axis=0)


def explain(values: np.ndarray) -> dict[str, list[float] | float]:
    """Keep both the four coalition values and the exact explanations."""
    game = Game(n_players=2, normalize=False)
    game.game_values = dict(zip(transform_array_to_coalitions(MASKS), values.tolist(), strict=True))
    exact = ExactComputer(game)
    sv = exact(index="SV", order=1)
    pairs = exact(index="k-SII", order=2)
    return {"values": values.tolist(), "sv": [sv[(0,)], sv[(1,)]], "pair": pairs[(0, 1)]}


def portraits(ensemble: Representer, features: np.ndarray) -> dict:
    """Explain a two-player reference game for the ensemble and each fixed head."""
    predictor = ProblyPredictor(ensemble, class_index=1, member_ids=HEADS)
    scores = predictor.evaluate_outputs(features.reshape(len(INPUTS), -1))
    return {
        "outputs": {
            name: explain(scores[name])
            for name in ("probability", "total", "aleatoric", "epistemic")
        },
        "members": {
            head: {
                name: explain(scores[predictor.output_key(name, member=head)])
                for name in ("probability", "entropy")
            }
            for head in HEADS
        },
    }


def control(ensemble: Representer, features: np.ndarray) -> dict[str, int]:
    """Count paired class changes and common errors on the held-out photographs."""
    predictions = ensemble(features.reshape(-1, features.shape[-1]))
    mean_dog = categorical_from_mean(predictions).probabilities[:, 1]
    head_dog = predictions.samples.probabilities[:, :, 1]
    photos = np.arange(len(features))
    label = photos % 2
    aligned_rows = 2 * photos + label
    reversed_rows = 2 * photos + (1 - label)
    aligned = mean_dog[aligned_rows] >= 0.5
    reversed_class = mean_dog[reversed_rows] >= 0.5
    head_errors = (head_dog[:, reversed_rows] >= 0.5) != label
    return {
        "aligned": int((aligned == label).sum()),
        "reversed": int((reversed_class == label).sum()),
        "changed": int((aligned != reversed_class).sum()),
        "all_wrong": int(head_errors.all(axis=0).sum()),
    }


def main() -> None:
    """Regenerate the small static data file and print the paired controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pets", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New candidate data file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new file to keep the reviewed data intact: {args.output}")
    torch.set_num_threads(3)
    training_ids, control_ids = sample_ids(args.pets)
    names = np.concatenate([training_ids, control_ids])
    images = paired_images(args.pets, names)
    features = extract_features(args.model.resolve(), images)
    training, held_out, illustrated = np.split(features, [len(training_ids), len(names)])
    conditions = {}
    for rate in (50, 90, 100):
        ensemble = fit_heads(training[:, :, 0], rate)
        conditions[str(rate)] = portraits(ensemble, illustrated[:, :, 0])
        print(rate, control(ensemble, held_out[:, :, 0]))
    cls = fit_heads(training[:, :, 1], 100)
    print("Final CLS, 100", control(cls, held_out[:, :, 1]))
    data = {"inputs": INPUTS, "target": "dog", "conditions": conditions}
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(f"window.shapiqProbly = {payload};\n")


if __name__ == "__main__":
    main()
