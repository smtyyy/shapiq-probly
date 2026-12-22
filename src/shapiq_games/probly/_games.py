"""Scalar game views sharing representation inference and a bounded coalition cache."""

from __future__ import annotations

from collections import OrderedDict
from copy import copy
from functools import partial
from itertools import batched
from threading import Lock
from typing import TYPE_CHECKING, Self

import numpy as np

from shapiq.game import Game
from shapiq_games._base import as_bool_coalitions
from shapiq_games.vision._fill import fill_image, filled_images
from shapiq_games.vision._preprocess import as_rgb_array
from shapiq_games.vision._region_game import RegionGame
from shapiq_games.vision._regions import check_regions
from shapiq_games.vision._vit_features import ViTRegionFeatures

from ._predictor import ProblyPredictor, _output_name, _select_output

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from shapiq.typing import CoalitionMatrix, GameValues
    from shapiq_games.typing import Fill, MaskStrategy


_COALITION_CACHE_LOCK = Lock()


def _cache_capacity(cache_size: int) -> int:
    """Validate the maximum number of scalar coalition records."""
    if isinstance(cache_size, bool) or not isinstance(cache_size, int) or cache_size < 0:
        msg = "cache_size must be a nonnegative integer."
        raise ValueError(msg)
    return cache_size


class _CoalitionEvaluator:
    """Share scalar outputs, never representations or model copies, across game views."""

    def __init__(
        self,
        predictor: ProblyPredictor,
        inputs: Callable[[CoalitionMatrix], np.ndarray],
        *,
        n_players: int,
        cache_size: int,
    ) -> None:
        self.predictor = predictor
        self.inputs = inputs
        self.n_players = n_players
        self.cache_size = _cache_capacity(cache_size)
        self.batch_size = inputs.batch_size if isinstance(inputs, ViTRegionFeatures) else 1
        self.region_areas = (
            np.bincount(inputs.regions.ravel())
            if isinstance(inputs, ViTRegionFeatures) and inputs.mask_strategy == "remove"
            else None
        )
        self.cache: OrderedDict[bytes, dict[str, float]] = OrderedDict()

    def values(self, coalitions: CoalitionMatrix, output: str) -> GameValues:
        coalitions = as_bool_coalitions(coalitions)
        if coalitions.ndim != 2 or coalitions.shape[1] != self.n_players:
            msg = f"Expected {self.n_players} coalition columns, got shape {coalitions.shape}."
            raise ValueError(msg)
        rows: dict[bytes, list[int]] = {}
        for index, packed in enumerate(np.packbits(coalitions, axis=1)):
            rows.setdefault(packed.tobytes(), []).append(index)

        values = np.empty(len(coalitions), dtype=float)
        missing: list[bytes] = []
        with _COALITION_CACHE_LOCK:
            for key, positions in rows.items():
                outputs = self.cache.get(key)
                if outputs is None:
                    missing.append(key)
                else:
                    self.cache.move_to_end(key)
                    values[positions] = _select_output(outputs, output)

        # ViT patches have equal area. Group equal sequence lengths before splitting the
        # request so that the token remover can batch them even for uneven region grids.
        areas = self.region_areas
        if areas is not None and len(missing) > self.batch_size:
            missing.sort(key=lambda key: int(coalitions[rows[key][0]] @ areas))
        for batch in batched(missing, self.batch_size):
            unique = coalitions[[rows[key][0] for key in batch]]
            predictions = self.predictor.evaluate_outputs(self.inputs(unique))
            for index, key in enumerate(batch):
                outputs = {name: float(vector[index]) for name, vector in predictions.items()}
                values[rows[key]] = _select_output(outputs, output)
                if self.cache_size:
                    with _COALITION_CACHE_LOCK:
                        self.cache[key] = outputs
                        self.cache.move_to_end(key)
                        if len(self.cache) > self.cache_size:
                            self.cache.popitem(last=False)
        return values

    def clear_cache(self) -> None:
        with _COALITION_CACHE_LOCK:
            self.cache.clear()


class ProblyGame(Game):
    """A scalar cooperative game of a probly representation predictor.

    The predictor receives boolean coalitions. Its preprocessing can map them to masked inputs,
    cached features, or any other caller-defined representation inputs. Output views share the
    predictor and a bounded cache containing scalar results for all configured outputs. They do
    not copy models or retain representations. Predictor configuration and model state must remain
    unchanged for the lifetime of the games.

    Attributes:
        predictor: The scalar prediction adapter.
        empty_value: The selected empty-coalition output before centering.
        original_model_output: The selected grand-coalition output before centering.

    Examples:
        >>> predictor = ProblyPredictor(
        ...     lambda coalitions: coalitions,
        ...     output="sum",
        ...     quantifier=lambda rows: {"sum": rows.sum(1), "twice": 2 * rows.sum(1)},
        ... )
        >>> game = ProblyGame(3, predictor)
        >>> game(np.array([[1, 0, 1]], dtype=bool))
        array([2.])
        >>> game.for_output("twice")(np.array([[1, 0, 1]], dtype=bool))
        array([4.])
    """

    def __init__(
        self,
        n_players: int,
        predictor: ProblyPredictor,
        *,
        output: str | None = None,
        normalize: bool = True,
        cache_size: int = 4096,
        verbose: bool = False,
    ) -> None:
        """Build a game whose representation input is its coalition matrix.

        Args:
            n_players: The positive number of players.
            predictor: A configured :class:`ProblyPredictor`. Its ``preprocess`` may look up
                cached features or construct model inputs from coalitions.
            output: The selected output, or ``None`` to use ``predictor.output``.
            normalize: Whether to subtract the empty-coalition output.
            cache_size: Maximum number of cached coalitions across all output views. Zero
                disables memoization. Only scalar outputs are retained.
            verbose: Whether to show progress while evaluating the game.

        Raises:
            TypeError: If ``predictor`` is not a :class:`ProblyPredictor`.
            ValueError: If the player count, cache capacity or selected output is invalid.
        """
        if isinstance(n_players, bool) or not isinstance(n_players, int) or n_players <= 0:
            msg = "n_players must be a positive integer."
            raise ValueError(msg)
        if not isinstance(predictor, ProblyPredictor):
            msg = "predictor must be a ProblyPredictor."
            raise TypeError(msg)
        self.predictor = predictor
        self._output = _output_name(predictor.output if output is None else output)
        self._center = normalize
        self._evaluator = _CoalitionEvaluator(
            predictor, np.asarray, n_players=n_players, cache_size=cache_size
        )
        self._initialize(n_players, normalize=normalize, verbose=verbose)

    def _initialize(self, n_players: int, *, normalize: bool, verbose: bool) -> None:
        self.empty_value = float(
            self._evaluator.values(np.zeros((1, n_players), dtype=bool), self.output)[0]
        )
        self.original_model_output = float(
            self._evaluator.values(np.ones((1, n_players), dtype=bool), self.output)[0]
        )
        super().__init__(
            n_players,
            normalize=normalize,
            normalization_value=self.empty_value,
            verbose=verbose,
        )

    @property
    def output(self) -> str:
        """The selected scalar output of this game view."""
        return self._output

    def value_function(self, coalitions: CoalitionMatrix) -> GameValues:
        """Return the selected raw output for every coalition."""
        return self._evaluator.values(coalitions, self.output)

    def for_output(self, name: str, *, member: str | None = None) -> Self:
        """Create a scalar game view sharing the predictor and coalition cache.

        Args:
            name: A named predictor output. For a member, choose ``"probability"`` for the
                fixed target class or ``"entropy"`` for the member's entire class distribution.
            member: A stable ID from the predictor's ``member_ids``. Omit for aggregate outputs.

        Returns:
            A game with its own normalization and precomputed scalar table. Its centering choice
            matches this game, including when the current baseline happens to be zero.

        Raises:
            ValueError: If the output is not available.
        """
        view = copy(self)
        view._output = (  # noqa: SLF001 - another instance of this class
            _output_name(name) if member is None else self.predictor.output_key(name, member=member)
        )
        view._initialize(  # noqa: SLF001 - another instance of this class
            self.n_players, normalize=self._center, verbose=self.verbose
        )
        return view

    def clear_cache(self) -> None:
        """Clear scalar memoization shared by all views; keep precomputed game tables intact."""
        self._evaluator.clear_cache()


class ImageProblyGame(RegionGame):
    """A probly scalar output explained over regions of an RGB image.

    The standard constructor sends filled RGB images to the predictor. Use :meth:`from_features`
    for a vision transformer that removes regions before computing class-token features.
    Both paths use the same region plots, scalar output views and normalization.

    Attributes:
        predictor: The scalar prediction adapter.
        image: The explained RGB image.
        regions: The player assigned to every pixel.
        mask_strategy: The token intervention, or ``None`` for pixel replacement.

    Examples:
        >>> from shapiq_games.vision import grid_regions
        >>> image = np.full((4, 4, 3), 255, dtype=np.uint8)
        >>> predictor = ProblyPredictor(
        ...     lambda images: images,
        ...     output="brightness",
        ...     quantifier=lambda images: {"brightness": images.mean(axis=(1, 2, 3)) / 255},
        ... )
        >>> game = ImageProblyGame(
        ...     image, predictor, regions=grid_regions(4, 4, 2, 2), fill="black"
        ... )
        >>> game(np.array([[1, 0, 0, 1]], dtype=bool))
        array([0.5])
    """

    def __init__(
        self,
        image: np.ndarray | str | Path,
        predictor: ProblyPredictor,
        *,
        regions: np.ndarray,
        output: str | None = None,
        fill: Fill | np.ndarray = "mean",
        normalize: bool = True,
        cache_size: int = 4096,
        verbose: bool = False,
    ) -> None:
        """Build a game that replaces absent image regions with a fixed fill.

        Args:
            image: An RGB image array or image path. Float images in ``[0, 1]`` are scaled.
            predictor: A configured :class:`ProblyPredictor` receiving RGB image batches. Its
                preprocessing may perform feature extraction or conversion to model tensors.
            regions: Integer player labels of shape ``(height, width)``, using every label
                ``0, ..., n_players - 1``. Use ``vision.grid_regions`` for a regular grid.
            output: The selected output, or ``None`` to use ``predictor.output``.
            fill: The fixed replacement: ``"mean"``, ``"gray"``, ``"black"``, ``"blur"``, or
                another image of the same shape.
            normalize: Whether to subtract the empty-image output.
            cache_size: Maximum number of scalar coalition records shared by output views;
                zero disables memoization.
            verbose: Whether to show progress while evaluating the game.

        Raises:
            TypeError: If ``predictor`` is not a :class:`ProblyPredictor`.
            ValueError: If image regions, fill, cache capacity or output is invalid.
        """
        self.image = as_rgb_array(image).copy()
        if self.image.shape[0] == 0 or self.image.shape[1] == 0:
            msg = "The image must have nonempty height and width."
            raise ValueError(msg)
        self.regions = check_regions(regions, self.image)
        self.mask_strategy: MaskStrategy | None = None
        self._fill = fill_image(self.image, fill).copy()
        # Own immutable snapshots, so caller-side array mutation cannot change cached values.
        self.image.flags.writeable = False
        self.regions.flags.writeable = False
        self._fill.flags.writeable = False
        self._initialize(
            predictor,
            partial(filled_images, self.image, self.regions, self._fill),
            output=output,
            normalize=normalize,
            cache_size=cache_size,
            verbose=verbose,
        )

    @classmethod
    def from_features(
        cls,
        features: ViTRegionFeatures,
        predictor: ProblyPredictor,
        *,
        output: str | None = None,
        normalize: bool = True,
        cache_size: int = 4096,
        verbose: bool = False,
    ) -> Self:
        """Explain a predictor on the class tokens of a bound vision transformer.

        Choose pixel fill, zero-content masking or token removal when binding the image.
        For either token strategy, :meth:`masked_image` displays absent regions in gray
        only as a visual aid. The encoder receives the original visible patch embeddings.
        Uncached coalitions are encoded in batches. The predictor still evaluates one
        feature row at a time, keeping seeded member draws independent of the batch.

        Args:
            features: An image and its intervention from ``ViTRegionEncoder.bind``.
            predictor: A head predictor receiving float32 rows of shape ``(1, hidden_size)``.
                Its optional preprocessing may convert these features to tensors.
            output: The selected output, or ``None`` to use ``predictor.output``.
            normalize: Whether to subtract the empty-coalition output.
            cache_size: Maximum number of scalar coalition records shared by output views.
                Zero disables caching between calls.
            verbose: Whether to show progress while evaluating the game.

        Returns:
            A region game on the encoder's resized image and patch-aligned players.

        Raises:
            TypeError: If the features or predictor have the wrong type.
            ValueError: If the cache capacity or selected output is invalid.
        """
        if not isinstance(features, ViTRegionFeatures):
            msg = "features must be bound to an image using ViTRegionEncoder.bind."
            raise TypeError(msg)
        self = cls.__new__(cls)
        self.image = features.image
        self.regions = features.regions
        self.mask_strategy = features.mask_strategy
        self._fill = features.fill
        self._initialize(
            predictor,
            features,
            output=output,
            normalize=normalize,
            cache_size=cache_size,
            verbose=verbose,
        )
        return self

    def _initialize(
        self,
        predictor: ProblyPredictor,
        inputs: Callable[[CoalitionMatrix], np.ndarray],
        *,
        output: str | None,
        normalize: bool,
        cache_size: int,
        verbose: bool,
    ) -> None:
        if not isinstance(predictor, ProblyPredictor):
            msg = "predictor must be a ProblyPredictor."
            raise TypeError(msg)
        self.predictor = predictor
        self._output = _output_name(predictor.output if output is None else output)
        self._center = normalize
        self._evaluator = _CoalitionEvaluator(
            predictor,
            inputs,
            n_players=int(self.regions.max()) + 1,
            cache_size=cache_size,
        )
        super().__init__(normalize=normalize, verbose=verbose)

    @property
    def output(self) -> str:
        """The selected scalar output of this game view."""
        return self._output

    def _evaluate(self, coalitions: CoalitionMatrix) -> GameValues:
        return self._evaluator.values(coalitions, self.output)

    def for_output(self, name: str, *, member: str | None = None) -> Self:
        """Create another scalar image game sharing masking, predictor and coalition cache.

        Args:
            name: A named predictor output. For a member, choose ``"probability"`` for the
                fixed target class or ``"entropy"`` for the member's entire class distribution.
            member: A stable ID from the predictor's ``member_ids``. Omit for aggregate outputs.

        Returns:
            An image game with its own baseline and precomputed scalar table, using the same
            centering choice as this view.

        Raises:
            ValueError: If the output is not available.
        """
        view = copy(self)
        view._output = (  # noqa: SLF001 - another instance of this class
            _output_name(name) if member is None else self.predictor.output_key(name, member=member)
        )
        RegionGame.__init__(view, normalize=self._center, verbose=self.verbose)
        return view

    def clear_cache(self) -> None:
        """Clear scalar memoization shared by all views; keep precomputed game tables intact."""
        self._evaluator.clear_cache()
