"""Check the colour demo directly from five recorded dog probabilities per input."""

from __future__ import annotations

import hashlib
import json
from math import log
from pathlib import Path
from statistics import mean

import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "assets"
PORTRAITS = {
    "cat": "8f36c210781ab6d544521b71ba03cc146cfd878bdf47d152cc911053a6855d69",
    "dog": "becac02dc0e28d19016f6c6dffa57bcc7ddbdc49b0f67cc0cd0f5e7925470d10",
}
# Independent anchors from the selected fit, in fixed input and head order.
FINGERPRINTS = {
    "50": "beb5ffd6d069168a5d2d10eab89ef16d4a56fb440ed71ec9a1d733af8c6b3daf",
    "90": "cfed89ee810d91078952f5a25cf313647e725fa04d12fab138a7c253c9c4c7b2",
    "100": "5af1e4168e704983f821dc597ec5667b9a41a16ea0f367aa6acfc735cde73eb1",
}


def entropy(p: float) -> float:
    """Binary entropy in nats, including deterministic outcomes."""
    return -sum(q * log(q) for q in (p, 1 - p) if q > 0)


def check_game(game: dict, expected: list[float]) -> None:
    """Check all four values, both orders, efficiency and the mixed difference."""
    a, blue, dog, both = expected
    portrait = ((dog - a) + (both - blue)) / 2
    colour = ((blue - a) + (both - dog)) / 2
    np.testing.assert_equal(set(game), {"values", "sv", "pair"})
    np.testing.assert_allclose(game["values"], expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(game["sv"], [portrait, colour], atol=1e-12, rtol=0)
    np.testing.assert_allclose(sum(game["sv"]), both - a, atol=1e-12, rtol=0)
    np.testing.assert_allclose(game["pair"], (both - dog) - (blue - a), atol=1e-12, rtol=0)


def check(data: dict) -> None:
    """Validate identities before computing aggregate scores independently of either library."""
    np.testing.assert_equal(data["target"], "dog")
    np.testing.assert_equal(data["inputs"], ["cat-yellow", "cat-blue", "dog-yellow", "dog-blue"])
    np.testing.assert_equal(set(data["conditions"]), set(FINGERPRINTS))
    for rate, condition in data["conditions"].items():
        members = condition["members"]
        np.testing.assert_equal(list(members), [f"Head {i}" for i in range(1, 6)])
        rows = [head["probability"]["values"] for head in members.values()]
        np.testing.assert_equal(np.shape(rows), (5, 4))
        ordered = ",".join(f"{p:.8f}" for row in rows for p in row)
        np.testing.assert_equal(hashlib.sha256(ordered.encode()).hexdigest(), FINGERPRINTS[rate])
        for member, row in zip(members.values(), rows, strict=True):
            np.testing.assert_equal(all(0 <= p <= 1 for p in row), desired=True)
            check_game(member["probability"], row)
            check_game(member["entropy"], list(map(entropy, row)))

        columns = list(zip(*rows, strict=True))
        probability = list(map(mean, columns))
        total = list(map(entropy, probability))
        aleatoric = [mean(map(entropy, column)) for column in columns]
        epistemic = [tu - au for tu, au in zip(total, aleatoric, strict=True)]
        outputs = condition["outputs"]
        check_game(outputs["probability"], probability)
        check_game(outputs["total"], total)
        check_game(outputs["aleatoric"], aleatoric)
        check_game(outputs["epistemic"], epistemic)


if __name__ == "__main__":
    for animal, digest in PORTRAITS.items():
        np.testing.assert_equal(
            hashlib.sha256((ASSETS / f"{animal}.webp").read_bytes()).hexdigest(), digest
        )
    script = (ASSETS / "data.js").read_text(encoding="utf-8").strip()
    check(json.loads(script.removeprefix("window.shapiqProbly = ").removesuffix(";")))
    print("Both portraits, all 48 selections and 30 member games verified.")
