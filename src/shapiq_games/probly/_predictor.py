"""Convert representations into scalar predictions without discarding the representation API."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from lazy_dispatch import lazydispatch
from shapiq.utils.modules import safe_isinstance
from shapiq_games._optional import require

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from probly.quantification import Decomposition

    from shapiq.typing import FloatVector


@lazydispatch
def _as_numpy(value: object) -> np.ndarray:
    """Convert an output to a detached floating NumPy array."""
    array = np.asarray(value)
    if np.ma.is_masked(value) or array.dtype.kind not in "biuf":
        msg = "Output values must be real numbers without masked entries."
        raise ValueError(msg)
    return array.astype(float, copy=False)


@_as_numpy.register("torch.Tensor")
def _torch_as_numpy(value: object) -> np.ndarray:
    """Convert a Torch output without importing Torch for NumPy users."""
    tensor = cast("Any", value).detach()
    if tensor.is_complex():
        msg = "Output values must be real numbers."
        raise ValueError(msg)
    return tensor.cpu().double().numpy()


def _output_name(output: object) -> str:
    """Validate a scalar output's name."""
    if not isinstance(output, str) or not output.strip():
        msg = "output must be a nonempty string."
        raise ValueError(msg)
    return output


def _member_key(name: str, member: str) -> str:
    """Namespace the two member-level measures in the existing scalar cache."""
    return f"{name}[{member}]"


def _builtin_outputs(
    representation: object,
    *,
    class_index: int | None,
    base: float | None,
    member_ids: tuple[str, ...] | None,
) -> tuple[dict[str, object], int]:
    """Use probly's categorical entropy decomposition and mean-distribution decider."""
    require("probly", purpose="categorical uncertainty quantification", extra="probly")
    from probly.decider import categorical_from_mean
    from probly.quantification import decompose, entropy
    from probly.representation.distribution import (
        CategoricalDistribution,
        CategoricalDistributionSample,
    )

    if isinstance(representation, CategoricalDistributionSample):
        if representation.is_weighted:
            msg = (
                "Weighted categorical entropy is unsupported by the selected probly revision. "
                "Supply an explicit custom quantifier with the required weight semantics."
            )
            raise ValueError(msg)
        if representation.sample_size == 0:
            msg = "A categorical distribution sample must contain at least one member."
            raise ValueError(msg)
    elif not isinstance(representation, CategoricalDistribution):
        msg = (
            "The built-in quantifier requires a categorical distribution or an unweighted "
            "sample of categorical distributions. Supply a custom quantifier for other "
            "representations."
        )
        raise TypeError(msg)

    distribution = categorical_from_mean(representation)
    probabilities = _as_numpy(distribution.probabilities)
    if probabilities.ndim != 2 or probabilities.shape[0] != 1 or probabilities.shape[1] == 0:
        msg = (
            "The mean categorical distribution must have shape (1, n_classes), got "
            f"{probabilities.shape}. Keep the input row and class axes explicit."
        )
        raise ValueError(msg)
    if not np.isfinite(probabilities).all():
        msg = "Categorical probabilities must be finite."
        raise ValueError(msg)
    if np.any((probabilities < 0) | (probabilities > 1)) or not np.allclose(
        probabilities.sum(axis=-1), 1.0
    ):
        msg = "Categorical probabilities must be in [0, 1] and sum to one."
        raise ValueError(msg)
    outputs = _decomposition_outputs(decompose(representation, base=base))
    if class_index is not None:
        if class_index >= probabilities.shape[1]:
            msg = f"class_index={class_index} is out of range for {probabilities.shape[1]} classes."
            raise ValueError(msg)
        outputs["probability"] = probabilities[:, class_index]
    if member_ids is not None:
        if not isinstance(representation, CategoricalDistributionSample):
            msg = "member_ids require an unweighted categorical sample."
            raise ValueError(msg)
        if representation.sample_size != len(member_ids):
            msg = f"Expected {len(member_ids)} members, got {representation.sample_size}."
            raise ValueError(msg)
        # probly exposes samples with the member axis first, regardless of the storage axis.
        samples = representation.samples
        if not isinstance(samples, CategoricalDistribution):
            msg = "Member views require a stacked sample of categorical distributions."
            raise TypeError(msg)
        entropies = _as_numpy(entropy(samples, base=base))
        for i, member in enumerate(member_ids):
            outputs[_member_key("entropy", member)] = entropies[i]
        if class_index is not None:
            target_probabilities = _as_numpy(samples.probabilities)[..., class_index]
            for i, member in enumerate(member_ids):
                outputs[_member_key("probability", member)] = target_probabilities[i]
    return outputs, probabilities.shape[1]


def _decomposition_outputs(decomposition: Decomposition) -> dict[str, object]:
    """Expose the supported scalar notions present in this probly decomposition."""
    return {
        name: decomposition[name]
        for name in ("total", "aleatoric", "epistemic")
        if name in decomposition
    }


def _named_outputs(
    result: Mapping[str, object] | Decomposition,
) -> Mapping[str, object]:
    """Translate probly's notion keys via the public decomposition lookup."""
    if safe_isinstance(result, "probly.quantification.Decomposition"):
        return _decomposition_outputs(cast("Decomposition", result))
    return cast("Mapping[str, object]", result)


class ProblyPredictor:
    """Adapt a representation predictor to scalar shapiq model outputs.

    The built-in quantifier explains categorical entropy in nats (``base=None``): total entropy
    of the mean predictive distribution, mean member entropy (aleatoric), and their difference
    (epistemic). First-order categorical distributions provide only total entropy. A fixed
    ``class_index`` additionally exposes its mean ``"probability"``. Other representations and
    measures can be used with an explicit custom quantifier.

    Scalar evaluation always processes one row at a time. When an evaluation context is supplied,
    each row starts with the same seed, independently of batching and order. A stochastic
    predictor must supply an evaluation context that restores its RNG and model state. The
    supplied predictor and preprocessing must otherwise be deterministic and unchanged while
    games or caches use them. Model sampling, missing-feature imputation, and Shapley approximation
    are separate sources of randomness.

    With member IDs the built-in quantifier also exposes individual probabilities and
    entropies. The caller must guarantee the same member order for every input. An identical
    seed alone cannot ensure this for models with input-dependent random draws.

    Attributes:
        representer: The supplied representation-producing callable.
        class_index: The fixed class whose probability is exposed, if any.
        base: The entropy logarithm base; ``None`` means nats.
        random_state: The seed passed to each evaluation context.

    Examples:
        A custom quantifier can use any representation without importing probly:

        >>> predictor = ProblyPredictor(
        ...     lambda rows: rows,
        ...     output="score",
        ...     quantifier=lambda rows: {"score": rows.sum(axis=1)},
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
                Custom measures control their own scale and weighting.
            class_index: A nonnegative fixed class index for built-in mean probability output.
                No class is automatically selected.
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
        self._output_names: tuple[str, ...] | None = None
        self._n_classes: int | None = None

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

    def _context(self) -> AbstractContextManager[object]:
        if self._evaluation_context is None:
            return nullcontext()
        return self._evaluation_context(self.random_state)

    def _represent(self, batch: np.ndarray) -> object:
        inputs = batch if self._preprocess is None else self._preprocess(batch)
        return self.representer(inputs)

    def represent(self, batch: np.ndarray) -> object:
        """Build the original representation for an input batch without scalar reduction.

        This lower-level operation forwards the complete batch. Unlike scalar evaluation, its
        batching and sample identity are controlled by the caller. The configured context wraps
        preprocessing and representation construction.

        Args:
            batch: The input array with rows on axis zero.

        Returns:
            The original representation, retaining sample axes and weights.
        """
        batch = _input_batch(batch)
        with self._context():
            return self._represent(batch)

    def _quantify(self, representation: object) -> dict[str, float]:
        """Validate one row of outputs and detach its scalars from the model."""
        n_classes = self._n_classes
        if self._quantifier is None:
            outputs, n_classes = _builtin_outputs(
                representation,
                class_index=self.class_index,
                base=self.base,
                member_ids=self.member_ids,
            )
            if self._n_classes is not None and n_classes != self._n_classes:
                msg = f"Expected {self._n_classes} classes, got {n_classes}."
                raise ValueError(msg)
        elif isinstance(self._quantifier, Mapping):
            outputs = {name: measure(representation) for name, measure in self._quantifier.items()}
        else:
            outputs = _named_outputs(self._quantifier(representation))
        if not isinstance(outputs, Mapping) or not outputs:
            msg = "quantifier must return a nonempty mapping of output names to vectors."
            raise ValueError(msg)
        for name in outputs:
            _output_name(name)
        names = tuple(sorted(outputs))
        if self._output_names is not None and names != self._output_names:
            msg = "The quantifier's output names must remain the same across evaluations."
            raise ValueError(msg)
        result = {}
        for name in names:
            values = _as_numpy(outputs[name])
            if values.shape != (1,):
                msg = f"Output {name!r} must have shape (1,), got {values.shape}."
                raise ValueError(msg)
            if not np.isfinite(values).all():
                msg = f"Output {name!r} must contain only finite values."
                raise ValueError(msg)
            result[name] = float(values[0])
        self._output_names = names
        self._n_classes = n_classes
        return result

    def evaluate_outputs(self, batch: np.ndarray) -> dict[str, FloatVector]:
        """Evaluate all configured outputs, independently for every input row.

        Args:
            batch: The input array with rows on axis zero.

        Returns:
            A mapping of output names to finite floating vectors of shape ``(n_rows,)``.

        Raises:
            ValueError: If the quantifier's output names, shapes or values are invalid, or an
                empty batch is supplied before any output names have been established.
        """
        batch = _input_batch(batch)
        if batch.shape[0] == 0:
            if self._output_names is None:
                msg = "Evaluate a nonempty batch before requesting empty output vectors."
                raise ValueError(msg)
            return {name: np.empty(0, dtype=float) for name in self._output_names}
        collected: dict[str, list[float]] = {}
        for index in range(batch.shape[0]):
            with self._context():
                outputs = self._quantify(self._represent(batch[index : index + 1]))
            for name, value in outputs.items():
                collected.setdefault(name, []).append(value)
        return {name: np.array(values, dtype=float) for name, values in collected.items()}

    def __call__(self, batch: np.ndarray) -> FloatVector:
        """Return the selected scalar output for every input row."""
        return _select_output(self.evaluate_outputs(batch), self.output)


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


def _select_output[T](outputs: Mapping[str, T], output: str) -> T:
    """Select an existing output with an informative error."""
    if output not in outputs:
        msg = f"Output {output!r} is unavailable. Available outputs: {', '.join(sorted(outputs))}."
        raise ValueError(msg)
    return outputs[output]
