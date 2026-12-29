"""Offline checks for predictive quantities and scalar explanations."""

from __future__ import annotations

from contextlib import contextmanager, suppress

import numpy as np
import pytest

from shapiq_games.probly import ProblyPredictor

pytest.importorskip("probly")

from probly.representation.distribution import (
    create_categorical_distribution,
    create_gaussian_distribution,
)
from probly.representation.sample import create_sample


def _entropy(probabilities):
    probabilities = np.asarray(probabilities, dtype=float)
    terms = np.zeros_like(probabilities)
    positive = probabilities > 0
    terms[positive] = probabilities[positive] * np.log(probabilities[positive])
    return -terms.sum(axis=-1)


def _head_probabilities(x):
    x = np.asarray(x, dtype=float)
    first = 0.1 + 0.15 * x[:, 0] + 0.05 * x[:, 1]
    second = 0.85 - 0.2 * x[:, 0] - 0.1 * x[:, 2]
    return np.stack(
        [np.stack([first, 1 - first], axis=-1), np.stack([second, 1 - second], axis=-1)]
    )


def _sample_model(x, *, sample_axis=0):
    return create_sample(
        [create_categorical_distribution(p) for p in _head_probabilities(x)],
        sample_axis=sample_axis,
    )


def _coalitions(n_players=3):
    return np.array(
        [
            [bool(mask & (1 << player)) for player in range(n_players)]
            for mask in range(2**n_players)
        ]
    )


@pytest.mark.parametrize("sample_axis", [0, -1])
def test_entropy_outputs_match_independent_oracle_with_explicit_sample_axes(sample_axis):
    predictor = ProblyPredictor(lambda x: _sample_model(x, sample_axis=sample_axis), base=2)
    coalitions = _coalitions()
    probabilities = _head_probabilities(coalitions)
    total = _entropy(probabilities.mean(axis=0)) / np.log(2)
    aleatoric = _entropy(probabilities).mean(axis=0) / np.log(2)
    outputs = predictor.evaluate_outputs(coalitions)

    np.testing.assert_allclose(outputs["total"], total, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(outputs["aleatoric"], aleatoric, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(outputs["epistemic"], total - aleatoric, atol=1e-12)
    np.testing.assert_allclose(predictor(coalitions), total, atol=1e-12)


@pytest.mark.parametrize(
    ("heads", "total", "aleatoric", "epistemic"),
    [
        ([[1.0, 0.0], [0.0, 1.0]], 1.0, 0.0, 1.0),
        ([[0.5, 0.5], [0.5, 0.5]], 1.0, 1.0, 0.0),
        ([[1.0, 0.0], [1.0, 0.0]], 0.0, 0.0, 0.0),
    ],
)
def test_agreeing_and_opposing_heads_have_known_uncertainties(heads, total, aleatoric, epistemic):
    def represent(x):
        return create_sample(
            [create_categorical_distribution(np.tile(p, (len(x), 1))) for p in heads],
            sample_axis=0,
        )

    outputs = ProblyPredictor(represent, base=2).evaluate_outputs(np.ones((2, 1)))
    for name, expected in [("total", total), ("aleatoric", aleatoric), ("epistemic", epistemic)]:
        np.testing.assert_allclose(outputs[name], expected, atol=1e-12)


def test_default_entropy_is_in_nats_and_raw_representations_remain_available():
    predictor = ProblyPredictor(_sample_model)
    x = _coalitions()
    np.testing.assert_allclose(
        predictor(x), _entropy(_head_probabilities(x).mean(axis=0)), atol=1e-12
    )
    representation = predictor.represent(x)
    assert representation.sample_size == 2
    np.testing.assert_allclose(
        representation.sample_mean().probabilities, _head_probabilities(x).mean(axis=0)
    )


def test_first_order_distribution_reports_total_without_fabricating_a_decomposition():
    def represent(x):
        return create_categorical_distribution(np.tile([0.25, 0.75], (len(x), 1)))

    outputs = ProblyPredictor(represent).evaluate_outputs(np.ones((3, 1)))
    assert "aleatoric" not in outputs
    assert "epistemic" not in outputs
    np.testing.assert_allclose(outputs["total"], _entropy([0.25, 0.75]))
    with pytest.raises(ValueError, match=r"epistemic.*unavailable"):
        ProblyPredictor(represent, output="epistemic")(np.ones((1, 1)))


def test_probability_uses_one_explicit_fixed_class_across_all_coalitions():
    x = _coalitions()
    predictor = ProblyPredictor(_sample_model, output="probability", class_index=0)
    expected = _head_probabilities(x).mean(axis=0)[:, 0]
    np.testing.assert_allclose(predictor(x), expected)
    assert np.any(expected < 0.5)
    with pytest.raises(ValueError, match=r"probability.*unavailable"):
        ProblyPredictor(_sample_model, output="probability")(x)
    with pytest.raises(ValueError, match="class_index=2 is out of range"):
        ProblyPredictor(_sample_model, output="probability", class_index=2)(x)


def test_a_fixed_target_requires_a_stable_class_axis_across_calls():
    def represent(rows):
        classes = 2 if rows[0, 0] else 3
        return create_categorical_distribution(np.full((len(rows), classes), 1.0 / classes))

    predictor = ProblyPredictor(represent, class_index=0, output="probability")
    np.testing.assert_allclose(predictor(np.array([[0]])), [1 / 3])
    with pytest.raises(ValueError, match="Expected 3 classes, got 2"):
        predictor(np.array([[1]]))
    with pytest.raises(ValueError, match="Expected 3 classes, got 2"):
        predictor(np.array([[0], [1]]))


def test_weighted_entropy_samples_are_rejected_instead_of_using_inconsistent_means():
    def represent(x):
        sample = _sample_model(x)
        return type(sample)(
            array=sample.array, sample_axis=sample.sample_axis, weights=np.array([0.2, 0.8])
        )

    with pytest.raises(ValueError, match="Weighted categorical entropy"):
        ProblyPredictor(represent)(np.ones((1, 3)))


def test_empty_batch_preserves_established_output_names_and_shapes():
    predictor = ProblyPredictor(_sample_model, class_index=1)
    empty = np.empty((0, 3))
    with pytest.raises(ValueError, match="nonempty batch"):
        predictor.evaluate_outputs(empty)
    expected_names = predictor.evaluate_outputs(_coalitions()).keys()
    empty_outputs = predictor.evaluate_outputs(empty)
    assert empty_outputs.keys() == expected_names
    assert all(values.shape == (0,) for values in empty_outputs.values())


@pytest.mark.parametrize(
    ("parameter", "invalid_value"),
    [
        ("class_index", -1),
        ("class_index", True),
        ("base", 1),
        ("base", np.nan),
        ("base", [2]),
        ("random_state", -1),
        ("output", " "),
    ],
)
def test_invalid_configuration_is_rejected_before_prediction(parameter, invalid_value):
    with pytest.raises(ValueError, match=parameter):
        ProblyPredictor(_sample_model, **{parameter: invalid_value})


@pytest.mark.parametrize(
    "parameter", ["representer", "preprocess", "quantifier", "evaluation_context"]
)
def test_callbacks_must_be_callable(parameter):
    with pytest.raises(TypeError, match=parameter):
        ProblyPredictor(**{"representer": _sample_model, parameter: 42})


@pytest.mark.parametrize("batch", [np.array(1.0), np.ma.array([[1, 0]], mask=[[False, True]])])
def test_invalid_input_batch_does_not_reach_representer(batch):
    predictor = ProblyPredictor(lambda _: pytest.fail("unexpected prediction"))
    with pytest.raises(ValueError, match=r"row axis|masked"):
        predictor.evaluate_outputs(batch)
    with pytest.raises(ValueError, match=r"row axis|masked"):
        predictor.represent(batch)


def test_default_quantifier_requires_categorical_rows_with_an_explicit_class_axis():
    batch = np.array([[0.3, 0.7]])
    with pytest.raises(TypeError, match="categorical distribution"):
        ProblyPredictor(np.asarray)(batch)
    with pytest.raises(ValueError, match="shape"):
        ProblyPredictor(lambda rows: create_categorical_distribution(rows[0]))(batch)


def test_preprocessing_is_applied_before_representation():
    observed = []

    def represent(x):
        observed.append(x.copy())
        return _sample_model(x)

    x = np.zeros((2, 3))
    predictor = ProblyPredictor(represent, preprocess=lambda data: data + 1)
    np.testing.assert_allclose(predictor(x), ProblyPredictor(_sample_model)(x + 1))
    assert len(observed) == len(x)
    np.testing.assert_array_equal(np.concatenate(observed), x + 1)


def test_custom_regression_variance_quantifier_reuses_probly():
    from probly.quantification import SecondOrderVarianceDecomposition

    def represent(x):
        return create_sample(
            [
                create_gaussian_distribution(x[:, 0], np.full(len(x), 0.25)),
                create_gaussian_distribution(x[:, 0] + 2, np.full(len(x), 0.75)),
            ],
            sample_axis=0,
        )

    predictor = ProblyPredictor(represent, quantifier=SecondOrderVarianceDecomposition)
    outputs = predictor.evaluate_outputs(np.array([[0], [3]]))
    np.testing.assert_allclose(outputs["aleatoric"], 0.5, atol=1e-12)
    np.testing.assert_allclose(outputs["epistemic"], 1.0, atol=1e-12)
    np.testing.assert_allclose(outputs["total"], 1.5, atol=1e-12)


@pytest.mark.parametrize("axis", [0, 1])
def test_named_probly_measures_share_one_regression_sample_per_row(axis):
    from probly.quantification import sample_variance

    calls = []

    def represent(rows):
        calls.append(rows.copy())
        x = rows[:, 0]
        return create_sample([x, 3 * x], sample_axis=axis)

    measures = {
        "mean": lambda sample: sample.sample_mean(),
        "spread": lambda sample: sample.sample_std(ddof=0),
        "variance": sample_variance,
    }
    predictor = ProblyPredictor(represent, quantifier=measures, output="mean")
    measures.clear()
    outputs = predictor.evaluate_outputs(np.array([[-2], [3]]))
    assert len(calls) == 2
    np.testing.assert_allclose(outputs["mean"], [-4, 6])
    np.testing.assert_allclose(outputs["spread"], [2, 3])
    np.testing.assert_allclose(outputs["variance"], [4, 9])


def test_conformal_set_sizes_are_scalar_counts_without_an_entropy_decomposition():
    from probly.quantification import conformal_set_size
    from probly.representation.conformal_set import create_onehot_conformal_set

    predictor = ProblyPredictor(
        create_onehot_conformal_set,
        output="size",
        quantifier={"size": conformal_set_size},
    )
    rows = np.array([[False, True, True], [False, False, False], [True, False, False]])
    outputs = predictor.evaluate_outputs(rows)
    assert set(outputs) == {"size"}
    np.testing.assert_array_equal(outputs["size"], [2, 0, 1])


@pytest.mark.parametrize("parameter", [{"class_index": 0}, {"base": 2}])
def test_custom_measures_own_their_scale_and_target(parameter):
    with pytest.raises(ValueError, match="built-in quantifier"):
        ProblyPredictor(np.asarray, quantifier={"score": np.asarray}, **parameter)


def test_invalid_measure_mappings_fail_before_prediction():
    with pytest.raises(ValueError, match="at least one"):
        ProblyPredictor(np.asarray, quantifier={})
    with pytest.raises(TypeError, match="callable"):
        ProblyPredictor(np.asarray, quantifier={"score": None})
    with pytest.raises(ValueError, match="nonempty string"):
        ProblyPredictor(np.asarray, quantifier={"": np.asarray})


def test_custom_quantification_can_expose_nonadditive_outputs():
    predictor = ProblyPredictor(
        lambda x: x,
        output="width",
        quantifier=lambda x: {"width": x[:, 0] + 2, "another_measure": x[:, 0] + 3},
    )
    x = np.array([[1], [4]])
    np.testing.assert_array_equal(predictor(x), [3, 6])
    np.testing.assert_array_equal(predictor.evaluate_outputs(x)["another_measure"], [4, 7])


@pytest.mark.parametrize(
    "quantifier",
    [
        lambda x: x[:, 0],
        lambda x: {},
        lambda x: {"total": np.array([True])},
        lambda x: {"total": np.array([np.nan])},
        lambda x: {"total": np.array([np.inf])},
        lambda x: {"total": np.array([[1.0]])},
        lambda x: {"total": np.array([1.0, 2.0])},
        lambda x: {"total": 1.0},
        lambda x: {"total": np.array([0.5 + 2j])},
        lambda x: {"total": np.ma.array([1.3], mask=[True])},
        lambda x: {"total": np.array(["0.5"])},
    ],
)
def test_custom_quantifiers_must_return_finite_per_row_vectors(quantifier):
    with pytest.raises(ValueError):
        ProblyPredictor(lambda x: x, quantifier=quantifier)(np.ones((1, 1)))


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32, np.float64])
def test_custom_quantifiers_accept_real_valued_output_vectors(dtype):
    predictor = ProblyPredictor(np.asarray, quantifier={"total": lambda x: x[:, 0]})
    np.testing.assert_array_equal(predictor(np.array([[1], [2]], dtype=dtype)), [1.0, 2.0])


def test_custom_quantifier_missing_selected_output_fails():
    predictor = ProblyPredictor(
        lambda x: x, quantifier=lambda x: {"width": np.ones(len(x))}, output="total"
    )
    with pytest.raises(ValueError, match=r"total.*unavailable"):
        predictor(np.ones((1, 1)))


def test_custom_quantifier_output_names_must_remain_consistent_between_rows():
    predictor = ProblyPredictor(
        lambda x: x,
        quantifier=lambda x: {"total" if x[0, 0] == 0 else "different_output": np.ones(len(x))},
    )
    predictor.evaluate_outputs(np.array([[0]]))
    with pytest.raises(ValueError, match="output names"):
        predictor.evaluate_outputs(np.array([[1]]))


def test_custom_seed_context_fixes_draws_per_row_and_restores_external_numpy_rng():
    @contextmanager
    def context(seed):
        state = np.random.get_state()
        try:
            np.random.seed(seed)
            yield
        finally:
            np.random.set_state(state)

    predictor = ProblyPredictor(
        lambda x: x[:, 0] + np.random.uniform(size=len(x)),
        quantifier=lambda values: {"score": values},
        output="score",
        evaluation_context=context,
        random_state=4,
    )
    x = np.array([[1.0], [3.0], [5.0]])
    state = np.random.get_state()
    values = predictor(x)
    np.testing.assert_allclose(values - x[:, 0], np.repeat(values[0] - x[0, 0], 3))
    np.testing.assert_array_equal(predictor(x[::-1])[::-1], values)
    np.testing.assert_array_equal(state[1], np.random.get_state()[1])
    assert state[2:] == np.random.get_state()[2:]


def test_selected_measures_share_a_representation_and_keep_the_full_schema():
    calls = []

    def represent(batch):
        calls.append("model")
        return batch

    def mean(batch):
        calls.append("mean")
        return batch.mean(axis=1)

    def spread(batch):
        calls.append("spread")
        return batch.std(axis=1)

    predictor = ProblyPredictor(represent, quantifier={"mean": mean, "sd": spread}, output="sd")
    rows = np.array([[1.0, 3.0], [3.0, 7.0]])
    np.testing.assert_array_equal(predictor(rows), [1, 2])
    assert calls == ["model", "spread"] * len(rows)
    calls.clear()
    assert set(predictor.evaluate_outputs(rows[:0])) == {"mean", "sd"}
    outputs = predictor.evaluate_outputs(rows, outputs=("mean",))
    assert tuple(outputs) == ("mean",)
    np.testing.assert_array_equal(outputs["mean"], [2, 5])
    assert calls == ["model", "mean"] * len(rows)
    calls.clear()
    assert tuple(predictor.evaluate_outputs(rows)) == ("mean", "sd")
    assert calls == ["model", "mean", "spread"] * len(rows)


@pytest.mark.parametrize("outputs", [[], "total", ("",), (1,), ("total", "total"), ("other",)])
def test_invalid_selections_do_not_establish_a_partial_schema(outputs):
    predictor = ProblyPredictor(_sample_model)
    with pytest.raises(ValueError):
        predictor.evaluate_outputs(_coalitions(), outputs=outputs)
    assert len(predictor.evaluate_outputs(_coalitions())) == 3


def test_unused_measures_are_never_called():
    def unavailable(rows):
        pytest.fail("A measure outside the selection was evaluated.")

    predictor = ProblyPredictor(
        np.asarray, quantifier={"total": lambda rows: rows[:, 0], "other": unavailable}
    )
    np.testing.assert_array_equal(predictor(np.eye(2)), [1, 0])


def test_builtin_selects_only_the_requested_probly_component(monkeypatch):
    from probly import decider, quantification
    from probly.quantification import SecondOrderEntropyDecomposition

    def unavailable(*args, **kwargs):
        pytest.fail("An unrelated component was evaluated.")

    monkeypatch.setattr(SecondOrderEntropyDecomposition, "_epistemic", property(unavailable))
    monkeypatch.setattr(SecondOrderEntropyDecomposition, "_aleatoric", property(unavailable))
    monkeypatch.setattr(decider, "categorical_from_mean", unavailable)
    monkeypatch.setattr(quantification, "entropy", unavailable)
    predictor = ProblyPredictor(_sample_model, class_index=1, member_ids=("a", "b"))
    rows = _coalitions()
    np.testing.assert_allclose(predictor(rows), _entropy(_head_probabilities(rows).mean(axis=0)))
    member = predictor.output_key("probability", member="a")
    monkeypatch.setattr(quantification, "decompose", unavailable)
    np.testing.assert_allclose(
        predictor.evaluate_outputs(rows, outputs=[member])[member],
        _head_probabilities(rows)[0, :, 1],
    )


def test_custom_decomposition_does_not_evaluate_its_other_components(monkeypatch):
    from probly.quantification import SecondOrderEntropyDecomposition

    def unavailable(self):
        pytest.fail("Membership checked by computing a component.")

    monkeypatch.setattr(SecondOrderEntropyDecomposition, "_epistemic", property(unavailable))
    predictor = ProblyPredictor(_sample_model, quantifier=SecondOrderEntropyDecomposition)
    rows = _coalitions()
    np.testing.assert_allclose(predictor(rows), _entropy(_head_probabilities(rows).mean(axis=0)))


def test_failed_batch_does_not_freeze_output_names():
    def quantify(rows):
        if rows[0, 0] == 1:
            return {"score": np.array([np.nan])}
        return {"score" if rows[0, 0] == 0 else "next": rows[:, 0]}

    predictor = ProblyPredictor(np.asarray, quantifier=quantify)
    with pytest.raises(ValueError, match="finite"):
        predictor.evaluate_outputs(np.array([[0], [1]]))
    assert "next" in predictor.evaluate_outputs(np.array([[2]]))


def test_tabular_baseline_uses_the_same_distributions_as_the_classifiers():
    from probly.representer import representer
    from sklearn.datasets import make_moons
    from sklearn.neighbors import KNeighborsClassifier

    from shapiq import ExactComputer
    from shapiq_games import TabularLocalExplanation

    data, labels = make_moons(n_samples=240, noise=0.3, random_state=1)
    groups = np.split(np.arange(len(data)), 3)
    models = [KNeighborsClassifier(n_neighbors=4).fit(data[g], labels[g]) for g in groups]
    for model in models:
        np.testing.assert_array_equal(model.classes_, [0, 1])
    rows = np.array([[0.5, 0.15], [0.7, 0.15], [0.5, 0.0], [0.7, 0.0]])
    distributions = np.stack([m.predict_proba(rows) for m in models])
    np.testing.assert_allclose(distributions[:, 0, 1], [0.5, 0.5, 0.5])
    np.testing.assert_allclose(distributions[:, -1, 1], [1, 0.5, 0])
    expected = _entropy(distributions.mean(0)) - _entropy(distributions).mean(0)
    predictor = ProblyPredictor(representer(models, sample_axis=0), output="epistemic")
    game = TabularLocalExplanation(
        predictor, data=data, x=rows[-1], imputer="baseline", baseline=rows[0], normalize=False
    )
    np.testing.assert_allclose(game(_coalitions(2)), expected, atol=1e-12)
    a, x, y, b = expected
    exact = ExactComputer(game)
    values = exact(index="SV", order=1)
    assert values[(0,)] == pytest.approx((x - a + b - y) / 2)
    assert values[(1,)] == pytest.approx((y - a + b - x) / 2)
    assert exact(index="k-SII", order=2)[0, 1] == pytest.approx(b - x - y + a)


def test_tabular_games_explain_forest_mean_and_tree_spread_from_the_same_baseline():
    from probly.representer import representer
    from sklearn.ensemble import RandomForestRegressor

    from shapiq import ExactComputer
    from shapiq_games import TabularLocalExplanation

    rows = _coalitions(2).astype(float)
    forest = RandomForestRegressor(n_estimators=5, random_state=0).fit(rows, [1, 4, 3, 10])
    trees = representer(forest.estimators_, sample_axis=0)
    measures = {
        "mean": lambda sample: sample.sample_mean(),
        "spread": lambda sample: sample.sample_std(ddof=0),
    }
    predictions = np.stack([tree.predict(rows) for tree in forest.estimators_])
    for name, expected in (("mean", forest.predict(rows)), ("spread", predictions.std(axis=0))):
        predictor = ProblyPredictor(trees, quantifier=measures, output=name)
        game = TabularLocalExplanation(
            predictor, data=rows, x=rows[-1], imputer="baseline", baseline=rows[0], normalize=False
        )
        np.testing.assert_allclose(game(_coalitions(2)), expected)
        values = ExactComputer(game)(index="SV", order=1)
        assert values.baseline_value == pytest.approx(expected[0])
        assert values[(0,)] + values[(1,)] == pytest.approx(expected[-1] - expected[0])


def test_context_cannot_silently_leave_a_row_uninitialized():
    def fail(rows):
        message = "prediction failed"
        raise ValueError(message)

    predictor = ProblyPredictor(fail, evaluation_context=lambda seed: suppress(ValueError))
    for evaluate in (predictor.represent, predictor.evaluate_outputs):
        with pytest.raises(RuntimeError, match="suppressed"):
            evaluate(np.ones((2, 1)))


def test_unknown_output_of_known_schema_fails_before_model_call():
    def unavailable(rows):
        pytest.fail("Schema is already available.")

    predictor = ProblyPredictor(unavailable, quantifier={"mean": np.mean})
    with pytest.raises(ValueError, match="unavailable"):
        predictor.evaluate_outputs(np.ones((1, 1)), outputs=["absent"])


def test_concurrent_first_calls_cannot_publish_incompatible_schemas():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    gate = Barrier(2)

    def quantify(rows):
        gate.wait(timeout=10)
        return {str(rows[0, 0]): rows[:, 0]}

    predictor = ProblyPredictor(np.asarray, quantifier=quantify)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(predictor.evaluate_outputs, np.array([[i]])) for i in range(2)]
    errors = [future.exception() for future in futures if future.exception() is not None]
    assert len(errors) == 1
    assert isinstance(errors[0], ValueError)
    assert "output names" in str(errors[0])
    success = next(future.result() for future in futures if future.exception() is None)
    assert predictor.evaluate_outputs(np.empty((0, 1))).keys() == success.keys()


def test_outputs_are_captured_before_the_context_restores_model_buffers():
    buffer = np.array([np.nan])

    @contextmanager
    def temporary_state(seed):
        buffer[0] = 42
        try:
            yield
        finally:
            buffer[0] = np.nan

    predictor = ProblyPredictor(
        lambda rows: buffer,
        quantifier={"total": lambda values: values},
        evaluation_context=temporary_state,
    )
    np.testing.assert_array_equal(predictor(np.ones((2, 1))), [42.0, 42.0])
    assert np.isnan(buffer[0])
