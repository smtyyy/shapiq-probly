"""The common Oxford Pets split and head optimization protocol for frozen encoders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import OxfordIIITPet

if TYPE_CHECKING:
    from pathlib import Path

    from experiments._shared.runtime import HeadCheckpoint
    from probly.representation import Representation

Split = Literal["trainval", "test"]
SPLITS: tuple[Split, Split] = ("trainval", "test")


@dataclass(frozen=True)
class OxfordTraining:
    """Fixed split, initialization and optimization choices shared by both training conditions."""

    seed: int = 0
    head_seeds: tuple[int, ...] = (0, 1, 2)
    batch_size: int = 64
    max_epochs: int = 30
    patience: int = 5
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.5


class PreparedData(TypedDict):
    """Public Oxford datasets and fixed, disjoint experimental selections."""

    datasets: dict[Split, OxfordIIITPet]
    identities: dict[Split, list[str]]
    labels: dict[Split, torch.Tensor]
    classes: list[str]
    train: torch.Tensor
    validation: torch.Tensor


class TensorRepresenter(Protocol):
    """The narrow tensor-to-representation interface used by the public probly representer."""

    def __call__(self, batch: torch.Tensor) -> Representation: ...

    def represent(self, batch: torch.Tensor) -> Representation: ...


def prepare_data(
    topic: Path, config: OxfordTraining, *, data_root: Path | None = None, download: bool = True
) -> PreparedData:
    """Load the official Oxford splits and fix the training and validation sets."""
    data_root = topic / "data" if data_root is None else data_root
    datasets: dict[Split, OxfordIIITPet] = {
        split: OxfordIIITPet(data_root, split=split, target_types="category", download=download)
        for split in SPLITS
    }
    identities: dict[Split, list[str]] = {}
    labels: dict[Split, torch.Tensor] = {}
    for split, dataset in datasets.items():
        annotation = data_root / "oxford-iiit-pet" / "annotations" / f"{split}.txt"
        rows = [
            line.split()
            for line in annotation.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        identities[split] = [row[0] for row in rows]
        labels[split] = torch.tensor([int(row[1]) - 1 for row in rows], dtype=torch.long)
        if len(dataset) != len(rows):
            msg = "Dataset and annotation lengths differ."
            raise ValueError(msg)
    if set(identities["trainval"]) & set(identities["test"]):
        msg = "Official training and test identities overlap."
        raise ValueError(msg)
    classes = list(datasets["trainval"].classes)
    if classes != list(datasets["test"].classes) or len(classes) != 37:
        msg = "Expected the same 37 Oxford Pet classes in both splits."
        raise ValueError(msg)
    train, validation = train_test_split(
        np.arange(len(datasets["trainval"])),
        test_size=0.2,
        random_state=config.seed,
        stratify=labels["trainval"].numpy(),
    )
    return {
        "datasets": datasets,
        "identities": identities,
        "labels": labels,
        "classes": classes,
        "train": torch.as_tensor(train),
        "validation": torch.as_tensor(validation),
    }


def train_head(
    head: nn.Sequential,
    features: torch.Tensor,
    labels: torch.Tensor,
    indices: torch.Tensor,
    validation: torch.Tensor,
    seed: int,
    config: OxfordTraining,
) -> HeadCheckpoint:
    """Fit one independently initialized probly head and select its best CPU checkpoint."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        head.cpu().float()
        loader = DataLoader(
            TensorDataset(features[indices], labels[indices]),
            batch_size=config.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        criterion = nn.CrossEntropyLoss()
        best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
        history: list[float] = []
        for epoch in range(1, config.max_epochs + 1):
            head.train()
            for batch, target in loader:
                optimizer.zero_grad(set_to_none=True)
                criterion(head(batch), target).backward()
                optimizer.step()
            head.eval()
            with torch.no_grad():
                loss = float(criterion(head(features[validation]), labels[validation]))
            if not np.isfinite(loss):
                msg = "Training produced a non-finite validation loss."
                raise ValueError(msg)
            history.append(loss)
            if loss < best_loss:
                best_loss, best_epoch, stale = loss, epoch, 0
                best_state = {
                    name: value.detach().clone() for name, value in head.state_dict().items()
                }
            else:
                stale += 1
            if stale >= config.patience:
                break
    if best_state is None:
        msg = "Training produced no valid checkpoint."
        raise RuntimeError(msg)
    return {"state": best_state, "best_epoch": best_epoch, "validation_loss": history}
