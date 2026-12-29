"""Convert representations into scalar predictions without discarding the representation API."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from threading import Lock
from typing import TYPE_CHECKING, cast

import numpy as np

from shapiq.utils.modules import safe_isinstance
from shapiq_games._optional import require

if TYPE_CHECKING:
    from collections.abc import Generator
    from contextlib import AbstractContextManager

    from probly.quantification import Decomposition
    from probly.quantification.notion import NotionName
    from probly.representation.distribution import CategoricalDistribution

    from shapiq.typing import FloatVector


type _Schema = tuple[tuple[str, ...], int | None]

_AGGREGATES = ("total", "aleatoric", "epistemic")
_SCHEMA_LOCK = Lock()


def _check_schema(previous: _Schema | None, current: _Schema) -> None:
    if previous is None:
        return
    if current[0] != previous[0]:
        msg = "The quantifier's output names must remain the same across evaluations."
        raise ValueError(msg)
    if current[1] != previous[1]:
        msg = f"Expected {previous[1]} classes, got {current[1]}."
        raise ValueError(msg)


def _as_numpy(value: object) -> np.ndarray:
    """Convert an output to a detached floating NumPy array."""
    if safe_isinstance(value, "torch.Tensor"):
        import torch

        tensor = cast("torch.Tensor", value).detach()
        if tensor.is_complex() or tensor.dtype == torch.bool:
            msg = "Output values must be real numbers."
            raise ValueError(msg)
        return tensor.cpu().double().numpy()
    array = np.asarray(value)
    if np.ma.is_masked(value) or array.dtype.kind not in "iuf":
        msg = "Output values must be real numbers without masked entries."
        raise ValueError(msg)
    return array.astype(float, copy=False)


def _output_name(output: object) -> str:
    """Validate a scalar output's name."""
    if not isinstance(output, str) or not output.strip():
        msg = "output must be a nonempty string."
        raise ValueError(msg)
    return output


def _member_key(name: str, member: str) -> str:
    """Keep member quantities distinct from aggregate measures."""
    return f"{name}[{member}]"


def _select(names: tuple[str, ...], requested: tuple[str, ...] | None) -> tuple[str, ...]:
    """Resolve a fixed selection against the full schema, without reading any values."""
    if requested is None:
        return names
    for name in requested:
        if name not in names:
            msg = f"Output {name!r} is unavailable. Available outputs: {', '.join(names)}."
            raise ValueError(msg)
    return requested


def _decomposition_names(decomposition: Decomposition) -> tuple[str, ...]:
    """Inspect component types. Older probly releases evaluate membership tests."""
    from probly.quantification import notion_registry

    components = decomposition.components
    return tuple(name for name in _AGGREGATES if notion_registry[name] in components)


def _scalars(name: str, values: object, size: int) -> FloatVector:
    """Check that the result assigns one finite real number to each input."""
    vector = _as_numpy(values)
    if vector.shape != (size,):
        msg = f"Output {name!r} must have shape ({size},), got {vector.shape}."
        raise ValueError(msg)
    if not np.isfinite(vector).all():
        msg = f"Output {name!r} must contain only finite values."
        raise ValueError(msg)
    return vector


class ProblyPredictor:
    """Adapt a representation predictor to scalar shapiq model outputs.

    The built-in quantifier explains categorical entropy in nats (``base=None``): total entropy
    of the mean predictive distribution, mean member entropy (aleatoric), and their difference
    (epistemic). First-order categorical distributions provide only total entropy. A fixed
    ``class_index`` additionally exposes its mean ``"probability"``. Other representations and
    measures can be used with an explicit custom quantifier.

    Scalar evaluation processes one input row at a time so that changing the batch size
    cannot change the model's arithmetic or random draws. With an evaluation context,
    each row starts with the same seed, independently of its position. A stochastic
    predictor must supply an evaluation context that restores its RNG and model state. The
    supplied predictor and preprocessing must otherwise be deterministic and unchanged while
    games or caches use them. Model sampling, missing-feature imputation, and Shapley approximation
    are separate sources of randomness.

    The built-in measures require unweighted samples. With member IDs they also expose
    individual probabilities and entropies. The caller must guarantee the same member order
    for every input. A seed alone cannot ensure this with input-dependent random draws.

    Attributes:
        representer: The supplied representation-producing callable.
        class_index: The fixed class whose probability is exposed, if any.
        base: The entropy logarithm base; ``None`` means nats.
        random_state: The seed passed to each evaluation context.

    Examples:
        Select just one of several named measures when calling the predictor:

        >>> predictor = ProblyPredictor(
        ...     lambda rows: rows,
        ...     output="score",
        ...     quantifier={"score": lambda x: x.sum(axis=1), "min": lambda x: x.min(axis=1)},
        ... )
        >>> predictor(np.array([[1., 2.], [3., 4.]]))
        array([3., 7.])
    """

    def __init__(
        self,
        representer: Callable[..., object],
        *,
        output: str = "total",
        preprocess: Callable[[np.ndarray], object] | None = None,
        quantifier: (
            Callable[..., Mapping[str, object] | Decomposition]
            | Mapping[str, Callable[..., object]]
            | None
        ) = None,
        class_index: int | None = None,
        member_ids: Sequence[str] | None = None,
        base: float | None = None,
        evaluation_context: Callable[[int], AbstractContextManager[object]] | None = None,
        random_state: int = 0,
    ) -> None:
        """Configure representation construction and scalar quantification.

        Args:
            representer: A callable, such as a probly ``Representer``, returning a representation
                for a batch. Model transformations, fitting and sampler construction belong to
                the caller.
            output: The selected output name. Defaults to ``"total"``.
            preprocess: Optional deterministic conversion from a NumPy input batch to the
                representer's input, for example image feature extraction or tensor conversion.
            quantifier: Optional mapping of names to measures, each called on the same
                representation. Alternatively, pass one callable returning a mapping of named
                vectors or a probly decomposition with scalar components. Each output must
                provide one finite real number per row, with the same names across evaluations.
                Only requested named measures are called.
                A single callable controls which quantities it computes internally.
                Custom measures control their own scale and weighting.
            class_index: A nonnegative fixed class index for built-in mean probability output.
                No class is automatically selected. All members must return classes in the same
                order. Check the models' class labels before creating the representer.
            member_ids: Unique names in the fixed order of the categorical sample. Enables
                individual probability and entropy outputs with the built-in quantifier.
            base: Entropy base greater than one. The default ``None`` gives nats.
            evaluation_context: Optional factory accepting a seed and returning a fresh context
                manager around preprocessing, representation construction and quantification.
                It must restore RNG and model state even if evaluation fails.
            random_state: The nonnegative seed reused for every singleton evaluation.

        Raises:
            TypeError: If the representation producer or optional callbacks are not callable.
            ValueError: If the output name, class index, logarithm base or seed is invalid.
        """
        if not callable(representer):
            msg = "representer must be callable."
            raise TypeError(msg)
        for name, callback in (
            ("preprocess", preprocess),
            ("evaluation_context", evaluation_context),
        ):
            if callback is not None and not callable(callback):
                msg = f"{name} must be callable or None."
                raise TypeError(msg)
        if class_index is not None and (
            isinstance(class_index, bool) or not isinstance(class_index, int) or class_index < 0
        ):
            msg = "class_index must be a nonnegative integer or None."
            raise ValueError(msg)
        if base is not None and (
            not isinstance(base, int | float | np.integer | np.floating)
            or not np.isfinite(base)
            or base <= 1
        ):
            msg = "base must be finite and greater than one, or None."
            raise ValueError(msg)
        if isinstance(random_state, bool) or not isinstance(random_state, int) or random_state < 0:
            msg = "random_state must be a nonnegative integer."
            raise ValueError(msg)
        if quantifier is not None:
            if member_ids is not None or base is not None or class_index is not None:
                msg = "member_ids, base and class_index require the built-in quantifier."
                raise ValueError(msg)
            if isinstance(quantifier, Mapping):
                if not quantifier:
                    msg = "quantifier must define at least one measure."
                    raise ValueError(msg)
                measures: dict[str, Callable[..., object]] = {}
                for name, measure in quantifier.items():
                    if not callable(measure):
                        msg = f"Measure {name!r} must be callable."
                        raise TypeError(msg)
                    measures[_output_name(name)] = measure
                quantifier = measures
            elif not callable(quantifier):
                msg = "quantifier must be a callable or a mapping of names to measures."
                raise TypeError(msg)
        if member_ids is not None and (
            isinstance(member_ids, str)
            or not isinstance(member_ids, Sequence)
            or not member_ids
            or any(not isinstance(key, str) or not key.strip() for key in member_ids)
            or len(set(member_ids)) != len(member_ids)
        ):
            msg = "member_ids must be an ordered sequence of unique nonempty strings."
            raise ValueError(msg)
        self.member_ids = None if member_ids is None else tuple(member_ids)
        self.representer = representer
        self.class_index = class_index
        self.base = base
        self.random_state = random_state
        self._output = _output_name(output)
        self._preprocess = preprocess
        self._quantifier = quantifier
        self._evaluation_context = evaluation_context
        self._schema: _Schema | None = (
            (tuple(quantifier), None) if isinstance(quantifier, Mapping) else None
        )

    @property
    def output(self) -> str:
        """The scalar output selected by :meth:`__call__`."""
        return self._output

    def output_key(self, name: str, *, member: str | None = None) -> str:
        """Return the scalar key for an aggregate or a named member of the sample.

        Args:
            name: A configured output, or ``probability`` or ``entropy`` for a member.
            member: A declared member ID, or None for an aggregate.

        Returns:
            The corresponding key in :meth:`evaluate_outputs`.

        Raises:
            ValueError: If the member or member-level measure is unavailable.
        """
        if member is None:
            return _output_name(name)
        if self.member_ids is None or member not in self.member_ids:
            msg = f"Unknown member {member!r}. Configure member_ids on the predictor."
            raise ValueError(msg)
        if name not in ("probability", "entropy"):
            msg = "A member output must be 'probability' or 'entropy'."
            raise ValueError(msg)
        if name == "probability" and self.class_index is None:
            msg = "Member probabilities require class_index."
            raise ValueError(msg)
        return _member_key(name, member)

    @contextmanager
    def _context(self) -> Generator[None]:
        if self._evaluation_context is None:
            yield
            return
        with self._evaluation_context(self.random_state):
            yield
            return
        msg = "evaluation_context suppressed a prediction error."
        raise RuntimeError(msg)

    def _represent(self, batch: np.ndarray) -> object:
        inputs = batch if self._preprocess is None else self._preprocess(batch)
        return self.representer(inputs)

    def represent(self, batch: np.ndarray) -> object:
        """Build the original representation for an input batch without scalar reduction.

        This operation always forwards the complete batch in a single context. For a stochastic
        model, the caller controls batching and sample identity here.

        Args:
            batch: The input array with rows on axis zero.

        Returns:
            The original representation, retaining sample axes and weights.
        """
        batch = _input_batch(batch)
        with self._context():
            return self._represent(batch)

    def _member_outputs(
        self,
        predictions: CategoricalDistribution,
        names: tuple[str, ...],
        selected: tuple[str, ...],
        *,
        probability: bool,
    ) -> dict[str, object]:
        """Slice the exposed member axis before quantifying a subset of draws."""
        from probly.quantification import entropy

        targets = set(selected)
        indices = [i for i, name in enumerate(names) if name in targets]
        if not indices:
            return {}
        if len(indices) != len(names):
            getitem = getattr(predictions, "__getitem__", None)
            if not callable(getitem):
                msg = "Member selection requires an indexable categorical distribution."
                raise TypeError(msg)
            predictions = getitem(np.asarray(indices))
        values = (
            predictions.probabilities[..., self.class_index]
            if probability
            else entropy(predictions, base=self.base)
        )
        return {names[index]: values[row] for row, index in enumerate(indices)}

    def _categorical_outputs(
        self, representation: object, requested: tuple[str, ...] | None, size: int
    ) -> tuple[dict[str, object], tuple[str, ...], int]:
        """Quantify only selected outputs of an unweighted categorical prediction."""
        require("probly", purpose="categorical uncertainty quantification", extra="probly")
        from probly.decider import categorical_from_mean
        from probly.quantification import decompose
        from probly.representation.distribution import (
            CategoricalDistribution,
            CategoricalDistributionSample,
        )

        members = self.member_ids or ()
        if isinstance(representation, CategoricalDistributionSample):
            if representation.is_weighted:
                msg = (
                    "Weighted categorical entropy is inconsistent across supported probly releases. "
                    "Supply a custom quantifier with explicit weight semantics."
                )
                raise ValueError(msg)
            count = representation.sample_size
            if count == 0:
                msg = "A categorical distribution sample must contain at least one member."
                raise ValueError(msg)
            if members and len(members) != count:
                msg = f"Expected {len(members)} members, got {count}."
                raise ValueError(msg)
            predictions = representation.samples
            shape = (count, size)
            names = _AGGREGATES
        elif isinstance(representation, CategoricalDistribution):
            if members:
                msg = "member_ids require an unweighted categorical sample."
                raise ValueError(msg)
            predictions = representation
            shape = (size,)
            names = ("total",)
        else:
            msg = (
                "The built-in quantifier requires a categorical distribution or a sample of "
                "categorical distributions. Supply a custom quantifier for other representations."
            )
            raise TypeError(msg)
        if not isinstance(predictions, CategoricalDistribution):
            msg = "The built-in quantifier requires stacked categorical distributions."
            raise TypeError(msg)
        n_classes = predictions.num_classes
        if getattr(predictions, "shape", None) != shape or n_classes == 0:
            msg = f"Expected categorical batch shape {shape} with a separate class axis."
            raise ValueError(msg)
        if self.class_index is not None:
            if self.class_index >= n_classes:
                msg = f"class_index={self.class_index} is out of range for {n_classes} classes."
                raise ValueError(msg)
            names += ("probability",)
        entropies = tuple(_member_key("entropy", member) for member in members)
        probabilities = (
            tuple(_member_key("probability", member) for member in members)
            if self.class_index is not None
            else ()
        )
        available = names + entropies + probabilities
        selected = _select(available, requested)
        values: dict[str, object] = {}
        aggregates = [name for name in selected if name in _AGGREGATES]
        if aggregates:
            decomposition = decompose(representation, base=self.base)
            for name in aggregates:
                values[name] = decomposition[cast("NotionName", name)]
        if "probability" in selected:
            mean = categorical_from_mean(representation)
            values["probability"] = mean.probabilities[:, self.class_index]
        if members:
            values.update(self._member_outputs(predictions, entropies, selected, probability=False))
            values.update(
                self._member_outputs(predictions, probabilities, selected, probability=True)
            )
        return values, available, n_classes

    def _quantify(
        self, batch: np.ndarray, requested: tuple[str, ...] | None
    ) -> tuple[dict[str, float], _Schema]:
        """Capture one row before the context can restore or reuse model buffers."""
        representation = self._represent(batch)
        n_classes = None
        if self._quantifier is None:
            values, names, n_classes = self._categorical_outputs(
                representation, requested, len(batch)
            )
        elif isinstance(self._quantifier, Mapping):
            names = tuple(self._quantifier)
            values = {
                name: self._quantifier[name](representation) for name in _select(names, requested)
            }
        else:
            outputs = self._quantifier(representation)
            if safe_isinstance(outputs, "probly.quantification.Decomposition"):
                names = _decomposition_names(cast("Decomposition", outputs))
            elif isinstance(outputs, Mapping):
                names = tuple(sorted(_output_name(name) for name in outputs))
            else:
                names = ()
            if not names:
                msg = "quantifier must return a nonempty mapping of output names to vectors."
                raise ValueError(msg)
            mapping = cast("Mapping[str, object]", outputs)
            values = {name: mapping[name] for name in _select(names, requested)}
        results = {
            name: float(_scalars(name, values[name], len(batch))[0]) for name in requested or names
        }
        return results, (names, n_classes)

    def evaluate_outputs(
        self, batch: np.ndarray, *, outputs: Sequence[str] | None = None
    ) -> dict[str, FloatVector]:
        """Evaluate several scalar targets on the same representation.

        Args:
            batch: Input array with rows on axis zero, evaluated individually.
            outputs: Distinct output names, including keys from :meth:`output_key`. The default
                evaluates all configured targets supported by the representation. A subset limits
                quantification, not the number of ensemble members sampled by the representer.

        Returns:
            A mapping of output names to finite floating vectors of shape ``(n_rows,)``.

        Raises:
            ValueError: If the selection, shapes or values are invalid, the output schema
                changes or an empty batch is supplied before output names are known.
        """
        batch = _input_batch(batch)
        requested = None
        if outputs is not None:
            if isinstance(outputs, str) or not isinstance(outputs, Sequence) or not outputs:
                msg = "outputs must be a nonempty sequence of distinct output names."
                raise ValueError(msg)
            requested = tuple(_output_name(name) for name in outputs)
            if len(set(requested)) != len(requested):
                msg = "outputs must contain distinct names."
                raise ValueError(msg)
        schema = self._schema
        if schema is not None:
            selected = _select(schema[0], requested)
            if len(batch) == 0:
                return {name: np.empty(0, dtype=float) for name in selected}
        elif len(batch) == 0:
            msg = "Evaluate a nonempty batch before requesting empty output vectors."
            raise ValueError(msg)

        collected: dict[str, FloatVector] = {}
        for i in range(len(batch)):
            with self._context():
                values, current = self._quantify(batch[i : i + 1], requested)
            _check_schema(schema, current)
            schema = current
            for name, value in values.items():
                if name not in collected:
                    collected[name] = np.empty(len(batch), dtype=float)
                collected[name][i] = value

        # Publish only complete batches. Two concurrent first calls must agree as well.
        if schema is not None and self._schema != schema:
            with _SCHEMA_LOCK:
                _check_schema(self._schema, schema)
                self._schema = schema
        return collected

    def __call__(self, batch: np.ndarray) -> FloatVector:
        """Evaluate only the selected quantity and its dependencies."""
        return self.evaluate_outputs(batch, outputs=(self.output,))[self.output]


def _input_batch(batch: np.ndarray) -> np.ndarray:
    """Check the explicit input row axis."""
    if np.ma.is_masked(batch):
        msg = "Resolve masked input entries before constructing a prediction batch."
        raise ValueError(msg)
    batch = np.asarray(batch)
    if batch.ndim == 0:
        msg = "An input batch must have a row axis."
        raise ValueError(msg)
    return batch
