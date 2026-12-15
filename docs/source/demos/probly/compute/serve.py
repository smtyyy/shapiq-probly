"""Serve the built documentation and its live ViT demo on the local machine."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import tomllib
from collections import OrderedDict
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from socket import SOMAXCONN
from threading import Lock
from typing import TYPE_CHECKING, TypedDict, cast

import numpy as np
from capture import (
    CONFIG,
    HERE,
    NATIVE_SIDE,
    coalition_keys,
    load_heads,
    predict,
    rectangular_groups,
    snapshot_identity,
)
from pack import ASSET_VERSION, MEASURES, RESULTS, members_quantification
from PIL import Image

from shapiq_games.vision import ViTRegionEncoder

if TYPE_CHECKING:
    from socket import socket
    from socketserver import BaseServer

SCENE = "garage"
LAYOUT = "fine"
ENDPOINT = "/__probly__/predictions"
PLAYERS = 36
MAX_MASKS = 8
MAX_REQUEST_BYTES = 4096
CACHE_SIZE = 512
METHODS = ("ensemble", "dropout")


class Prediction(TypedDict):
    """One label's probabilities and four scores for a single coalition."""

    members: list[float]
    scores: dict[str, float]


class PredictionRow(TypedDict):
    """Browser prediction data and the Boolean coalition that produced them."""

    mask: list[bool]
    methods: dict[str, dict[str, Prediction]]


class RequestError(ValueError):
    """A client request that failed validation."""

    def __init__(self, status: HTTPStatus, message: str) -> None:
        """Keep the HTTP status with a message suitable for the caller."""
        super().__init__(message)
        self.status = status


def load_built_layout(assets: Path, model: dict, groups: np.ndarray) -> tuple[str, np.ndarray]:
    """Check the built layout and return its version and canonical RGB image."""
    script = (assets / "data.js").read_text(encoding="utf-8").strip()
    prefix = "window.SHAPIQ_PROBLY = "
    if not script.startswith(prefix) or not script.endswith(";"):
        msg = "Expected the probly data.js from a built documentation directory."
        raise ValueError(msg)
    data = json.loads(script[len(prefix) : -1])
    if not isinstance(data, dict) or data.get("version") != ASSET_VERSION:
        msg = "Unsupported probly demo data. Run pack.py and rebuild the docs."
        raise ValueError(msg)
    if data.get("encoder") != model:
        msg = "The built documentation uses a different model configuration. Rebuild the docs."
        raise ValueError(msg)
    try:
        scene = next(scene for scene in data["scenes"] if scene["id"] == SCENE)
        layout = next(layout for layout in scene["layouts"] if layout["id"] == LAYOUT)
        contents = (assets / layout["file"]).read_bytes()
        photo = (assets / scene["image"]).read_bytes()
    except (KeyError, StopIteration, TypeError) as error:
        msg = "Expected the Garage Solo image and 6 by 6 layout in data.js. Rebuild the docs."
        raise ValueError(msg) from error
    if hashlib.sha256(photo).hexdigest() != scene.get("imageDigest"):
        msg = "The built image does not match the recorded game. Rebuild the docs."
        raise ValueError(msg)
    version = hashlib.sha256(contents).hexdigest()
    game = json.loads(contents)
    if (
        version != layout.get("digest")
        or not isinstance(game, dict)
        or game.get("grid") != [NATIVE_SIDE, NATIVE_SIDE]
        or game.get("tokens") != groups.ravel().tolist()
        or not isinstance(game.get("names"), list)
        or len(game["names"]) != PLAYERS
    ):
        msg = "The built 6 by 6 layout does not match the recorded game. Rebuild the docs."
        raise ValueError(msg)
    with Image.open(BytesIO(photo)) as source:
        image = np.array(source.convert("RGB"))
    return version, image


def checked_members(members: np.ndarray, draws: int, rows: int, labels: int) -> None:
    """Check the draw, coalition, and label axes before caching or quantifying."""
    if (
        members.shape != (draws, rows, labels)
        or not np.isfinite(members).all()
        or not np.all((members >= 0) & (members <= 1))
    ):
        msg = f"Expected finite presence probabilities with shape {(draws, rows, labels)}."
        raise ValueError(msg)


class FinePredictions:
    """Look up measured masks and evaluate new masks on the same frozen model."""

    def __init__(
        self, assets: Path, snapshot: Path, checkpoint: Path, model: dict, device: str
    ) -> None:
        """Bind one model to the canonical 6 by 6 game published in the built docs."""
        groups = rectangular_groups(6)
        self.version, image = load_built_layout(assets, model, groups)
        self._labels = tuple(model["labels"])
        self._seed = model["dropoutSeed"]
        self._draws = (len(model["headSeeds"]), model["dropoutDraws"])
        if not snapshot.is_file():
            msg = (
                f"Missing local predictions at {snapshot}. Restore the matching garage-fine.npz "
                "or run capture.py and pack.py and rebuild the documentation."
            )
            raise FileNotFoundError(msg)
        manifest = json.loads((assets / "predictions.json").read_text(encoding="utf-8"))
        if (
            hashlib.sha256(snapshot.read_bytes()).hexdigest()
            != manifest["sha256"]["garage-fine.npz"]
        ):
            msg = "The 6 by 6 prediction snapshot does not match the built documentation."
            raise ValueError(msg)
        with np.load(snapshot, allow_pickle=False) as archive:
            if archive["identity"].item() != snapshot_identity(model, image, groups):
                msg = "The saved predictions belong to a different image, model, or layout."
                raise ValueError(msg)
            if tuple(archive["labels"].tolist()) != self._labels:
                msg = "The saved predictions have an unexpected order of labels."
                raise ValueError(msg)
            masks = archive["coalitions"]
            if masks.ndim != 2 or masks.shape[1] != PLAYERS or masks.dtype != np.bool_:
                msg = "The saved masks must contain 36 Boolean values per row."
                raise ValueError(msg)
            keys = coalition_keys(masks)
            if not len(keys) or np.any(np.diff(keys) <= 0):
                msg = "The saved masks must be unique and sorted by coalition key."
                raise ValueError(msg)
            self._saved_rows = {int(key): row for row, key in enumerate(keys)}
            self._saved = (archive["ensemble_predictions"], archive["dropout_predictions"])
        for values, draws in zip(self._saved, self._draws, strict=True):
            checked_members(values, draws, len(keys), len(self._labels))

        self._heads = load_heads(checkpoint, model)
        encoder = ViTRegionEncoder.from_pretrained(
            model["model"], revision=model["revision"], device=device, batch_size=16
        )
        self._features = encoder.bind(
            image, grid=(NATIVE_SIDE, NATIVE_SIDE), mask_strategy="remove"
        )
        if not np.array_equal(self._features.image, image):
            msg = "The live ViT must receive the displayed canonical image."
            raise ValueError(msg)
        self._token_groups = groups.ravel()
        self._cache: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._lock = Lock()

    def evaluate(self, masks: np.ndarray) -> list[PredictionRow]:
        """Return raw probabilities and probly scores in the requested coalition order."""
        keys = [int(key) for key in coalition_keys(masks)]
        measured: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        missing: dict[int, np.ndarray] = {}
        # Both paths through predict share the first head. The seeded dropout context alone
        # cannot protect an ensemble forward in another request from training-mode changes.
        with self._lock:
            for key, mask in zip(keys, masks, strict=True):
                if key in self._saved_rows:
                    index = self._saved_rows[key]
                    measured[key] = (self._saved[0][:, index, :], self._saved[1][:, index, :])
                elif key in self._cache:
                    measured[key] = self._cache[key]
                    self._cache.move_to_end(key)
                else:
                    missing[key] = mask
            if missing:
                native_masks = np.stack(list(missing.values()))[:, self._token_groups]
                features = self._features(native_masks)
                # The ViT pads batches consistently. Singleton head inputs also prevent
                # different CPU linear-algebra kernels from changing a cold row's last bits.
                predictions = [
                    predict(self._heads, row, seed=self._seed, draws=self._draws[1])
                    for row in np.split(features, len(features))
                ]
                ensemble, dropout = (
                    np.concatenate(samples, axis=1) for samples in zip(*predictions, strict=True)
                )
                checked_members(ensemble, self._draws[0], len(missing), len(self._labels))
                checked_members(dropout, self._draws[1], len(missing), len(self._labels))
                for index, key in enumerate(missing):
                    values = (ensemble[:, index, :].copy(), dropout[:, index, :].copy())
                    measured[key] = self._cache[key] = values
                    if len(self._cache) > CACHE_SIZE:
                        self._cache.popitem(last=False)

        rows: list[PredictionRow] = [{"mask": mask.tolist(), "methods": {}} for mask in masks]
        pairs = [measured[key] for key in keys]
        for method, samples in zip(METHODS, zip(*pairs, strict=True), strict=True):
            members = np.stack(samples, axis=1)
            scores = members_quantification(members, self._labels)
            for row, result in enumerate(rows):
                result["methods"][method] = {
                    label: {
                        "members": members[:, row, index].tolist(),
                        "scores": {
                            measure: float(scores[f"{label}.{measure}"][row])
                            for measure in MEASURES
                        },
                    }
                    for index, label in enumerate(self._labels)
                }
        return rows


def validated_masks(payload: object, version: str) -> np.ndarray:
    """Accept only bounded batches of Boolean masks for the built game."""
    if not isinstance(payload, dict) or set(payload) != {"scene", "layout", "version", "masks"}:
        msg = "Expected a JSON object with scene, layout, version, and masks."
        raise RequestError(HTTPStatus.BAD_REQUEST, msg)
    fields = cast("dict[str, object]", payload)
    if fields["scene"] != SCENE or fields["layout"] != LAYOUT:
        msg = "Only the Garage Solo 6 by 6 layout uses live predictions."
        raise RequestError(HTTPStatus.BAD_REQUEST, msg)
    if not isinstance(fields["version"], str):
        msg = "The layout version must be a string."
        raise RequestError(HTTPStatus.BAD_REQUEST, msg)
    if fields["version"] != version:
        msg = "The layout changed. Reload the page or restart the local preview after a rebuild."
        raise RequestError(HTTPStatus.CONFLICT, msg)
    masks = fields["masks"]
    if not isinstance(masks, list) or not masks:
        msg = "Provide a nonempty array of Boolean masks."
        raise RequestError(HTTPStatus.BAD_REQUEST, msg)
    if len(masks) > MAX_MASKS:
        msg = f"At most {MAX_MASKS} masks can be evaluated at once."
        raise RequestError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, msg)
    if any(
        not isinstance(mask, list)
        or len(mask) != PLAYERS
        or not all(isinstance(value, bool) for value in mask)
        for mask in masks
    ):
        msg = f"Each mask must contain exactly {PLAYERS} Boolean values."
        raise RequestError(HTTPStatus.BAD_REQUEST, msg)
    return np.asarray(masks, dtype=bool)


class PreviewServer(ThreadingHTTPServer):
    """Queue parallel browser asset requests using the system backlog on every Python version."""

    request_queue_size = SOMAXCONN


class PreviewHandler(SimpleHTTPRequestHandler):
    """Serve unchanged Sphinx pages and a single local predictions endpoint."""

    def __init__(
        self,
        request: socket,
        client_address: tuple[str, int],
        server: BaseServer,
        *,
        directory: Path,
        predictions: FinePredictions,
    ) -> None:
        """Associate this request with the built pages and shared evaluator."""
        self._predictions = predictions
        super().__init__(request, client_address, server, directory=directory)

    def end_headers(self) -> None:
        """Advertise live evaluation only with the matching local layout response."""
        if getattr(self, "path", "").partition("?")[0].endswith("/garage-fine.json"):
            self.send_header("X-Probly-Layout", self._predictions.version)
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _send_json(self, status: HTTPStatus, payload: dict) -> None:
        contents = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(contents)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(contents)

    def _read_json(self) -> object:
        if self.headers.get_content_type() != "application/json":
            msg = "Send a JSON request with Content-Type application/json."
            raise RequestError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, msg)
        length = self.headers.get("Content-Length", "")
        if not length.isascii() or not length.isdecimal() or len(length) > 10 or int(length) == 0:
            msg = "A positive Content-Length is required."
            raise RequestError(HTTPStatus.BAD_REQUEST, msg)
        if int(length) > MAX_REQUEST_BYTES:
            msg = "The request body is too large."
            raise RequestError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, msg)
        try:
            return json.loads(self.rfile.read(int(length)))
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as error:
            msg = "The request body is not valid JSON."
            raise RequestError(HTTPStatus.BAD_REQUEST, msg) from error

    def do_POST(self) -> None:
        """Return predictions for the requested masks or a JSON error."""
        if self.path != ENDPOINT:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown preview endpoint."})
            return
        try:
            version = self._predictions.version
            masks = validated_masks(self._read_json(), version)
            rows = self._predictions.evaluate(masks)
        except RequestError as error:
            self._send_json(error.status, {"error": str(error)})
        except Exception:
            logging.getLogger(__name__).exception("Live inference failed.")
            msg = "The model could not evaluate these masks. See the local preview log."
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": msg})
        else:
            self._send_json(
                HTTPStatus.OK, {"scene": SCENE, "layout": LAYOUT, "version": version, "rows": rows}
            )


def main() -> None:
    """Run the preview on loopback with the configured model and captured predictions."""
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html-dir", type=Path, default=HERE.parents[3] / "build" / "html")
    parser.add_argument("--port", type=int, default=8795)
    parser.add_argument("--heads", type=Path, default=HERE / "results" / "heads-four-label.pt")
    parser.add_argument("--snapshot", type=Path, default=RESULTS / "garage-fine.npz")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535.")
    if not (args.html_dir / "index.html").is_file():
        parser.error("--html-dir must point to built Sphinx HTML containing index.html.")
    if not (args.html_dir / "_static" / "demos" / "probly" / "data.js").is_file():
        parser.error("Build the probly demo before starting the local preview.")
    torch.set_num_threads(1)
    device = args.device
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    model = tomllib.loads(CONFIG.read_text(encoding="utf-8"))["encoder"]
    try:
        predictions = FinePredictions(
            args.html_dir / "_static" / "demos" / "probly", args.snapshot, args.heads, model, device
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    handler = partial(PreviewHandler, directory=args.html_dir.resolve(), predictions=predictions)
    with PreviewServer(("127.0.0.1", args.port), handler) as server:
        print(
            f"Live probly preview on http://127.0.0.1:{server.server_port}/index.html ({device})",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    main()
