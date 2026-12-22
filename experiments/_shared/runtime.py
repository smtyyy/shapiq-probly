"""Record runtime choices and artifact identities across image experiments."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from importlib.metadata import distribution, version
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Literal,
    TypedDict,
    cast as type_cast,
)

import torch

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True)
class RuntimeInfo:
    """The requested backend, verified backend, and actual precision of each stage."""

    requested_device: str
    device: str
    available_backends: dict[str, bool]
    platform: str
    thread_count: int
    feature_batch_size: int
    encoder_dtype: Literal["float32"]
    training_device: Literal["cpu"]
    training_dtype: Literal["float32"]
    head_inference_device: Literal["cpu"]
    head_inference_dtype: Literal["float64"]
    fallback_reason: str | None


class HeadCheckpoint(TypedDict):
    """A selected head state and the loss trace that selected it."""

    state: dict[str, torch.Tensor]
    best_epoch: int
    validation_loss: list[float]


def available_feature_backends() -> dict[str, bool]:
    """Report locally available feature-extraction backends without benchmarking them."""
    return {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }


def select_feature_device(requested: str) -> str:
    """Resolve auto as CUDA, MPS, then CPU; reject unavailable explicit selections."""
    available = available_feature_backends()
    if requested == "auto":
        return "cuda:0" if available["cuda"] else "mps" if available["mps"] else "cpu"
    if requested in ("cpu", "mps"):
        if not available[requested]:
            msg = f"Requested feature device {requested!r} is unavailable on this machine."
            raise ValueError(msg)
        return requested
    if re.fullmatch(r"cuda(?::(?:0|[1-9][0-9]*))?", requested):
        index = int(requested.partition(":")[2] or "0")
        if not available["cuda"] or index >= torch.cuda.device_count():
            msg = f"Requested feature device {requested!r} is unavailable on this machine."
            raise ValueError(msg)
        return f"cuda:{index}"
    msg = "feature_device must be 'auto', 'cpu', 'mps', 'cuda', or 'cuda:<index>'."
    raise ValueError(msg)


def known_backend_failure(error: RuntimeError | NotImplementedError, device: str) -> bool:
    """Recognize unsupported operations, backend initialization, and backend memory failures."""
    if isinstance(error, (NotImplementedError, torch.OutOfMemoryError)):
        return True
    message = str(error).lower()
    backend = device.partition(":")[0]
    if backend == "cuda" and any(
        phrase in message for phrase in ("nvidia driver", "no kernel image")
    ):
        return True
    if backend not in message:
        return False
    return any(
        phrase in message
        for phrase in (
            "out of memory",
            "not implemented",
            "not currently implemented",
            "could not run",
            "initialization",
            "initialisation",
            "not compiled",
            "not linked",
            "driver",
            "no kernel image",
            "not available",
        )
    )


def digest(value: object) -> str:
    """Hash reproducible metadata or a tensor without a pickle's incidental ordering."""
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().contiguous().numpy()
        content = f"{array.dtype}:{array.shape}:".encode() + array.tobytes()
    else:
        content = json.dumps(value, sort_keys=True).encode()
    return hashlib.sha256(content).hexdigest()


def package_versions() -> dict[str, str]:
    """Record package versions and the pinned probly source when available."""
    packages = ("shapiq", "probly", "torch", "torchvision", "numpy", "Pillow", "scikit-learn")
    result = {name: version(name) for name in packages}
    direct_url = distribution("probly").read_text("direct_url.json")
    if direct_url:
        info = type_cast("dict[str, object]", json.loads(direct_url))
        vcs_info = info.get("vcs_info")
        source = (
            type_cast("Mapping[str, object]", vcs_info).get("commit_id")
            if isinstance(vcs_info, dict)
            else info.get("url")
        )
        if isinstance(source, str):
            result["probly_source"] = source
    return result


def source_digest(topic: Path) -> str:
    """Identify the Python helpers actually shipped with this topic and its shared runtime."""
    return digest(
        {
            f"{folder.name}/{path.name}": hashlib.sha256(path.read_bytes()).hexdigest()
            for folder in (topic, Path(__file__).parent)
            for path in folder.glob("*.py")
        }
    )


def notebook_digest(topic: Path) -> str:
    """Hash ordered source cells, independently of outputs, execution counts and kernel state."""
    notebook = topic / f"{topic.name}.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    return digest([(cell["cell_type"], "".join(cell["source"])) for cell in cells])
