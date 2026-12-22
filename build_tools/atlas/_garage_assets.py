"""Check Garage Solo's published files without importing the model or running its packer."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

DEMO = Path("docs/source/demos/probly")
COMPUTE = DEMO / "compute"
CONFIG = COMPUTE / "scenes.toml"
ORIGINALS = (CONFIG, COMPUTE / "garage_solo.png")
PREVIEW_FILES = {*ORIGINALS, COMPUTE, COMPUTE / "README.md"}


def verify_assets(root: Path, inputs: dict[str, str]) -> None:
    """Bind the browser entry point and published files to pack.py's byte digests.

    The private prediction archive is not served and need not exist in this checkout.
    A complete asset set must be checked before either copying it or reusing a build.

    Args:
        root: Worktree that owns the demo.
        inputs: SHA-256 digests of the authored Sphinx inputs, by project-relative path.

    Raises:
        ValueError: A published file is missing or belongs to a different capture.
    """
    if not (root / DEMO).is_dir():
        return
    folder = DEMO / "assets"
    try:
        config = tomllib.loads((root / CONFIG).read_text(encoding="utf-8"))
        scene = config["garage"]
        report = json.loads((root / folder / "predictions.json").read_text(encoding="utf-8"))
        entry = (root / folder / "data.js").read_text(encoding="utf-8").strip()
        hashes = report["sha256"]
        digests = {path.name: inputs[path.as_posix()] for path in ORIGINALS}
        for name in ("garage.png", "garage-parts.json", "training.json"):
            digests[name] = inputs[(folder / name).as_posix()]
        broken = [name for name, digest in digests.items() if hashes.get(name) != digest]
        if report["encoder"] != config["encoder"]:
            broken.append("predictions.json")
        prefix = "window.SHAPIQ_PROBLY = "
        expected = {
            "version": 3,
            "scene": {
                "image": scene["image"],
                "imageDigest": digests[scene["image"]],
                "alt": scene["alt"],
                "credit": scene["credit"],
                "truth": scene["truth"],
            },
            "game": {"file": "garage-parts.json", "digest": digests["garage-parts.json"]},
        }
        if not (
            entry.startswith(prefix)
            and entry.endswith(";")
            and json.loads(entry[len(prefix) : -1]) == expected
        ):
            broken.append("data.js")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        msg = f"Incomplete Garage Solo demo. Restore the complete pack.py output. {exc}"
        raise ValueError(msg) from exc
    if broken:
        msg = f"Garage Solo mismatch in {', '.join(broken)}. Restore the matching pack.py output."
        raise ValueError(msg)
