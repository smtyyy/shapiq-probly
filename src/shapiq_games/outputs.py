"""Scalar games that share the evaluation of named outputs for the same coalitions."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Collection, Mapping
from itertools import batched
from threading import RLock
from typing import TYPE_CHECKING, Self, cast

import numpy as np

from shapiq.game import Game
from shapiq.utils.modules import safe_isinstance
from shapiq_games._base import as_bool_coalitions

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import ArrayLike

    from shapiq.typing import CoalitionMatrix, GameValues

__all__ = ["GameOutputs"]


def _checked_coalitions(coalitions: ArrayLike, n_players: int) -> CoalitionMatrix:
    """Check direct value-function and feature calls, which can bypass Game.__call__."""
    array = np.asarray(coalitions)
    if np.ma.is_masked(coalitions) or (
        array.dtype.kind != "b"
        and (array.dtype.kind not in "iuf" or not np.all((array == 0) | (array == 1)))
    ):
        msg = "Coalitions must contain only binary values (0 or 1)."
        raise ValueError(msg)
    masks = as_bool_coalitions(array)
    if masks.ndim != 2 or masks.shape[1] != n_players:
        msg = f"Expected a coalition matrix with {n_players} columns, got {masks.shape}."
        raise ValueError(msg)
    return masks


def _output_names(names: Collection[str]) -> frozenset[str]:
    if (
        isinstance(names, str)
        or not isinstance(names, Collection)
        or len(names) == 0
        or any(not isinstance(name, str) or not name.strip() for name in names)
        or len(set(names)) != len(names)
    ):
        msg = "outputs must be a nonempty collection of distinct, nonempty strings."
        raise ValueError(msg)
    return frozenset(names)


def _as_numpy(value: object, name: str) -> np.ndarray:
    """Convert an output to a detached floating NumPy array."""
    if safe_isinstance(value, "torch.Tensor"):
        import torch

        tensor = cast("torch.Tensor", value).detach()
        if tensor.is_complex() or tensor.dtype == torch.bool:
            msg = f"Output {name!r} must contain real numbers."
            raise ValueError(msg)
        return tensor.cpu().double().numpy()
    array = np.asarray(value)
    if np.ma.is_masked(value) or array.dtype.kind not in "iuf":
        msg = f"Output {name!r} must contain real numbers without masked entries."
        raise ValueError(msg)
    return array.astype(float, copy=False)


def _output_name(output: object, names: frozenset[str] | None = None) -> str:
    """Validate a scalar output's name."""
    if not isinstance(output, str) or not output.strip():
        msg = "output must be a nonempty string."
        raise ValueError(msg)
    if names is not None and output not in names:
        msg = f"Output {output!r} is unavailable. Available outputs: {sorted(names)}."
        raise ValueError(msg)
    return output


def _output_vector(name: str, values: object, size: int) -> GameValues:
    """Check that the result assigns one finite real number to each input."""
    vector = _as_numpy(values, name)
    if vector.shape != (size,):
        msg = f"Output {name!r} must have shape ({size},), got {vector.shape}."
        raise ValueError(msg)
    if not np.isfinite(vector).all():
        msg = f"Output {name!r} must contain only finite values."
        raise ValueError(msg)
    return vector


def _checked_outputs(
    result: Mapping[str, ArrayLike], names: frozenset[str] | None, size: int
) -> dict[str, GameValues]:
    """Validate every output before publishing any part of the batch."""
    if not isinstance(result, Mapping):
        msg = "The evaluator must return a mapping of output names to vectors."
        raise TypeError(msg)
    keys = _output_names(result.keys())
    if names is not None and keys != names:
        msg = f"Expected outputs {sorted(names)}, got {sorted(keys)}."
        raise ValueError(msg)
    return {name: _output_vector(name, values, size) for name, values in result.items()}


class _CoalitionEvaluator:
    """One bounded cache per source, shared by its scalar views."""

    def __init__(
        self,
        n_players: int,
        evaluator: Callable[[CoalitionMatrix], Mapping[str, ArrayLike]],
        names: frozenset[str] | None,
        cache_size: int,
        batch_size: int | None = None,
    ) -> None:
        self.n_players = n_players
        self._evaluate = evaluator
        self._names = names
        self._capacity = cache_size
        self.batch_size = batch_size
        self._cache: OrderedDict[bytes, dict[str, float]] = OrderedDict()
        self._lock = RLock()

    def __reduce__(self) -> tuple[type[Self], tuple[object, ...]]:
        """Recreate the process-local lock and start with a cold cache in a worker."""
        return type(self), (
            self.n_players,
            self._evaluate,
            self._names,
            self._capacity,
            self.batch_size,
        )

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def _recent_rows(self, keys: list[bytes]) -> dict[bytes, dict[str, float]]:
        """Only the last cache_size distinct masks can survive this request, newest first."""
        recent = {}
        for key in reversed(keys):
            if len(recent) == self._capacity:
                break
            recent[key] = self._cache.get(key, {})
        return recent

    def values(self, coalitions: CoalitionMatrix, output: str) -> GameValues:
        """Evaluate unique misses in first-seen order and restore the requested row order."""
        keys = [row.tobytes() for row in np.packbits(coalitions, axis=1)]
        with self._lock:
            _output_name(output, self._names)
            recent = self._recent_rows(keys)
            missing: dict[bytes, int] = {}
            scores: dict[bytes, float] = {}
            for i, key in enumerate(keys):
                if key in self._cache:
                    scores[key] = self._cache[key][output]
                else:
                    missing.setdefault(key, i)

            # Do not publish even an earlier chunk if a later one fails.
            for batch in batched(missing, self.batch_size or max(1, len(missing))):
                unique = coalitions[[missing[key] for key in batch]]
                vectors = _checked_outputs(self._evaluate(unique), self._names, len(batch))
                if self._names is None:
                    # A valid first response establishes the schema even for an unknown name.
                    self._names = frozenset(vectors)
                    _output_name(output, self._names)
                for i, key in enumerate(batch):
                    scores[key] = float(vectors[output][i])
                    if key in recent:
                        recent[key] = {name: float(vector[i]) for name, vector in vectors.items()}

            for key, row in reversed(recent.items()):
                self._cache[key] = row
                self._cache.move_to_end(key)
                if len(self._cache) > self._capacity:
                    self._cache.popitem(last=False)
            return np.fromiter((scores[key] for key in keys), dtype=float, count=len(keys))


class _OutputView(Game):
    """Common behavior of a fixed output in a coalition or region game."""

    _source: _CoalitionEvaluator
    _name: str
    empty_value: float
    original_model_output: float

    def _evaluate(self, coalitions: CoalitionMatrix) -> GameValues:
        return self._source.values(coalitions, self._name)

    def precompute(self, coalitions: CoalitionMatrix | None = None) -> None:
        """Keep the original baseline if the evaluator fails during precomputation."""
        # Game.precompute temporarily switches off centering to store raw values.
        baseline = self.normalization_value
        try:
            super().precompute(coalitions)
        finally:
            self.normalization_value = baseline


class _CoalitionGame(_OutputView):
    def __init__(
        self, source: _CoalitionEvaluator, name: str, *, normalize: bool, verbose: bool
    ) -> None:
        self._source = source
        self._name = name
        endpoints = np.zeros((2, source.n_players), dtype=bool)
        endpoints[1] = True
        empty, full = self._evaluate(endpoints)
        self.empty_value = float(empty)
        self.original_model_output = float(full)
        super().__init__(
            source.n_players,
            normalize=normalize,
            normalization_value=self.empty_value,
            verbose=verbose,
        )

    def value_function(self, coalitions: CoalitionMatrix) -> GameValues:
        """Return the selected raw output for every coalition."""
        return self._evaluate(_checked_coalitions(coalitions, self.n_players))


class GameOutputs:
    """Share one evaluation of several outputs across scalar games.

    Use this when different games query overlapping sets of coalitions. Each game retains its
    own baseline and precomputed table. Only raw output values are cached across games. The
    evaluator must give the same result for a coalition regardless of order, batch size or
    repetition. Create a new source when changing the model, inputs, random draws or outputs.

    Examples:
        >>> import numpy as np
        >>> from shapiq_games.outputs import GameOutputs
        >>> def evaluate(masks):
        ...     count = masks.sum(axis=1)
        ...     return {"count": count, "cost": 5 + 2 * count}
        >>> games = GameOutputs(3, evaluate, normalize=False)
        >>> games.for_output("cost")(np.array([1, 0, 1]))
        array([9.])
        >>> games.for_output("count")(np.array([1, 0, 1]))
        array([2.])
    """

    def __init__(
        self,
        n_players: int,
        evaluator: Callable[[CoalitionMatrix], Mapping[str, ArrayLike]],
        *,
        outputs: Collection[str] | None = None,
        normalize: bool = True,
        cache_size: int = 4096,
        verbose: bool = False,
    ) -> None:
        """Configure a shared source without calling the evaluator.

        Args:
            n_players: The positive number of players.
            evaluator: Maps a boolean matrix of shape ``(batch, n_players)`` to a nonempty
                mapping of names to finite real vectors of shape ``(batch,)``. Each call
                receives the distinct uncached masks in first-seen order.
            outputs: The exact set of names the evaluator returns. This allows rejecting unknown
                names before inference. By default the first valid response fixes the names.
                To compute a subset, configure the evaluator itself to return just those outputs.
            normalize: Subtract each output's own empty-coalition value when calling its game.
            cache_size: Maximum number of coalitions to keep, evicting the least recently used.
                Zero disables caching between calls. Views of a source share the cache in the
                same process.
            verbose: Whether each game displays its evaluation progress.

        Raises:
            TypeError: If the evaluator is not callable.
            ValueError: If the player count, cache size or declared names are invalid.
        """
        if isinstance(n_players, bool) or not isinstance(n_players, int) or n_players < 1:
            msg = "n_players must be a positive integer."
            raise ValueError(msg)
        if not callable(evaluator):
            msg = "evaluator must be callable."
            raise TypeError(msg)
        if isinstance(cache_size, bool) or not isinstance(cache_size, int) or cache_size < 0:
            msg = "cache_size must be a nonnegative integer."
            raise ValueError(msg)
        names = None if outputs is None else _output_names(outputs)
        self._source = _CoalitionEvaluator(n_players, evaluator, names, cache_size)
        self._normalize = normalize
        self._verbose = verbose

    def for_output(self, name: str) -> _OutputView:
        """Build a fresh scalar game, evaluating its empty and grand coalitions as needed.

        Args:
            name: An output of the evaluator.

        Returns:
            A game with the raw endpoint values ``empty_value`` and ``original_model_output``.
            Its ``value_function`` returns raw values, even when centering is enabled.

        Raises:
            ValueError: If the name is unavailable or the returned scores are invalid.
        """
        return _CoalitionGame(self._source, name, normalize=self._normalize, verbose=self._verbose)

    def clear_cache(self) -> None:
        """Clear shared scores, keeping output names, game baselines and precomputed tables."""
        self._source.clear_cache()
