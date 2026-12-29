"""Scalar region games sharing image masking, feature extraction and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from shapiq_games.outputs import GameOutputs, _checked_coalitions, _OutputView

from ._fill import fill_image, filled_images
from ._preprocess import as_rgb_array
from ._region_game import RegionGame
from ._regions import check_regions
from ._vit_features import ViTRegionEncoder, ViTRegionFeatures

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping
    from pathlib import Path

    import numpy as np
    from numpy.typing import ArrayLike

    from shapiq.typing import CoalitionMatrix, GameValues
    from shapiq_games.outputs import _CoalitionEvaluator
    from shapiq_games.typing import Fill

__all__ = ["image_outputs"]


@dataclass(frozen=True, eq=False)
class _ImageEvaluator:
    """Map only uncached masks to the inputs expected by the evaluator."""

    evaluate: Callable[[np.ndarray], Mapping[str, ArrayLike]]
    image: np.ndarray
    regions: np.ndarray
    fill: np.ndarray | None
    features: ViTRegionFeatures | None = None

    def __post_init__(self) -> None:
        for array in (self.image, self.regions, self.fill):
            if array is not None:
                array.setflags(write=False)

    def __reduce__(self) -> tuple[type[Self], tuple[object, ...]]:
        # Pickle protocol 4 forgets NumPy's read-only flags. Restore them in __post_init__.
        return type(self), (self.evaluate, self.image, self.regions, self.fill, self.features)

    def __call__(self, coalitions: CoalitionMatrix) -> Mapping[str, ArrayLike]:
        if self.features is not None:
            return self.evaluate(self.features(coalitions))
        if self.fill is None:
            msg = "Pixel replacement requires a fill image."
            raise ValueError(msg)
        return self.evaluate(filled_images(self.image, self.regions, self.fill, coalitions))


class _ImageGame(_OutputView, RegionGame):
    def __init__(
        self,
        source: _CoalitionEvaluator,
        name: str,
        inputs: _ImageEvaluator,
        *,
        normalize: bool,
        verbose: bool,
    ) -> None:
        self._source = source
        self._name = name
        self.image = inputs.image
        self.regions = inputs.regions
        self._fill = inputs.fill
        self.mask_strategy = None if inputs.features is None else inputs.features.mask_strategy
        super().__init__(normalize=normalize, verbose=verbose)

    def value_function(self, coalitions: CoalitionMatrix) -> GameValues:
        """Return the raw score, including the stored value of the empty coalition."""
        return super().value_function(_checked_coalitions(coalitions, self.n_players))


class _ImageOutputs(GameOutputs):
    def __init__(
        self,
        inputs: _ImageEvaluator,
        *,
        outputs: Collection[str] | None,
        normalize: bool,
        cache_size: int,
        verbose: bool,
    ) -> None:
        self._inputs = inputs
        super().__init__(
            int(inputs.regions.max()) + 1,
            inputs,
            outputs=outputs,
            normalize=normalize,
            cache_size=cache_size,
            verbose=verbose,
        )
        if inputs.features is None:
            # Use at most 16 RGB images, fewer above 64 MiB per batch.
            self._source.batch_size = max(1, min(16, (64 * 1024**2) // inputs.image.nbytes))
        else:
            # Limit temporary features while letting the encoder group many masks by
            # sequence length. 1024 float32 class tokens of a ViT-B take 3 MiB.
            self._source.batch_size = max(1024, inputs.features.batch_size)

    def for_output(self, name: str) -> _ImageGame:
        """Create a scalar region game sharing this image and its output cache."""
        return _ImageGame(
            self._source, name, self._inputs, normalize=self._normalize, verbose=self._verbose
        )


def image_outputs(
    image: np.ndarray | str | Path | ViTRegionFeatures,
    evaluator: Callable[[np.ndarray], Mapping[str, ArrayLike]],
    *,
    regions: np.ndarray | None = None,
    fill: Fill | np.ndarray | None = None,
    outputs: Collection[str] | None = None,
    normalize: bool = True,
    cache_size: int = 4096,
    verbose: bool = False,
) -> _ImageOutputs:
    """Share named scores across games whose players are regions of one image.

    Cache lookups happen before masking and feature extraction. For RGB inputs, replacement
    happens at the original resolution, before any resizing by the evaluator. For bound ViT
    features the intervention takes place on the resized image or its patch tokens. Gray in
    the preview of a token intervention only marks absent patches.

    Args:
        image: An RGB image array or path, or the result of
            :meth:`~shapiq_games.vision.ViTRegionEncoder.bind`.
            Float RGB images in ``[0, 1]`` are scaled to bytes.
        evaluator: Maps an RGB batch of shape ``(batch, height, width, 3)`` or a batch of
            bound float32 features of shape ``(batch, hidden_size)`` to named finite real
            vectors of shape ``(batch,)``. Large requests are split into batches. Keep the model
            fixed and ensure a row's scores are independent of the other rows.
        regions: For RGB inputs, an integer array with the image's height and width using
            every player label from zero to the maximum. See :func:`~shapiq_games.vision.grid_regions`.
        fill: RGB replacement for missing regions. Defaults to ``"mean"``. Also accepts
            ``"gray"``, ``"black"``, ``"blur"`` or another image of the same shape. Bound
            features already define the regions and intervention.
        outputs: The exact set of output names, inferred on first evaluation if omitted.
        normalize: Subtract each output's own empty-image score when calling its game.
        cache_size: Maximum number of coalitions cached across games. Zero disables caching.
        verbose: Whether each game displays its evaluation progress.

    Returns:
        A :class:`~shapiq_games.outputs.GameOutputs` source. Each ``for_output(name)`` gives a game
        with ``masked_image``, ``attribution_map`` and ``player_images``.

    Raises:
        TypeError: If the evaluator is not callable or the encoder is unbound.
        ValueError: If the regions, fill, output names or cache capacity are invalid.

    Examples:
        >>> import numpy as np
        >>> from shapiq_games.vision import image_outputs
        >>> def scores(images):
        ...     light = images.mean(axis=(1, 2, 3)) / 255
        ...     return {"brightness": light, "darkness": 1 - light}
        >>> white = np.full((1, 2, 3), 255, dtype=np.uint8)
        >>> games = image_outputs(white, scores, regions=np.array([[0, 1]]), fill="black")
        >>> games.for_output("brightness")(np.array([1, 0]))
        array([0.5])
    """
    if not callable(evaluator):
        msg = "evaluator must be callable."
        raise TypeError(msg)
    if isinstance(image, ViTRegionEncoder):
        msg = "Bind the encoder to an image using ViTRegionEncoder.bind first."
        raise TypeError(msg)
    if isinstance(image, ViTRegionFeatures):
        if regions is not None or fill is not None:
            msg = "Bound features already define the regions and fill or token strategy."
            raise ValueError(msg)
        inputs = _ImageEvaluator(evaluator, image.image, image.regions, image.fill, image)
    else:
        if regions is None:
            msg = "Provide regions for an RGB image."
            raise ValueError(msg)
        rgb = as_rgb_array(image).copy()
        if not rgb.size:
            msg = "The image must have nonempty height and width."
            raise ValueError(msg)
        labels = check_regions(regions, rgb)
        baseline = fill_image(rgb, "mean" if fill is None else fill).copy()
        inputs = _ImageEvaluator(evaluator, rgb, labels, baseline)
    return _ImageOutputs(
        inputs, outputs=outputs, normalize=normalize, cache_size=cache_size, verbose=verbose
    )
