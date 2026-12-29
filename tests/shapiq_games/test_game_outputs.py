"""Shared calls, independent game state and the evaluator contract."""

from __future__ import annotations

import pickle
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import numpy as np
import pytest

from shapiq import ExactComputer, Game
from shapiq_games.outputs import GameOutputs
from shapiq_games.vision import image_outputs


class _Scores:
    def __init__(self) -> None:
        self.calls = []

    def __call__(self, rows: np.ndarray) -> dict[str, np.ndarray]:
        self.calls.append(rows.copy())
        return {"size": rows.sum(1), "cost": 5 + rows @ np.array([1, 2, 4])}


@pytest.mark.parametrize("shared", [True, False])
def test_overlapping_queries_send_only_unique_misses_in_first_seen_order(*, shared):
    evaluator = _Scores()
    source = GameOutputs(3, evaluator, normalize=False)
    other = source if shared else GameOutputs(3, evaluator, normalize=False)
    assert not evaluator.calls
    size = source.for_output("size")
    cost = other.for_output("cost")
    assert not isinstance(source, Game)
    assert isinstance(size, Game)
    assert len(evaluator.calls) == (1 if shared else 2)
    np.testing.assert_array_equal(evaluator.calls[0], [[0, 0, 0], [1, 1, 1]])
    evaluator.calls.clear()

    a, b, c = np.eye(3, dtype=bool)[[2, 0, 1]]
    np.testing.assert_array_equal(size(np.array([a, b, b])), [1, 1, 1])
    np.testing.assert_array_equal(cost(np.array([b, c])), [6, 7])
    assert len(evaluator.calls) == 2
    assert all(rows.dtype == np.bool_ for rows in evaluator.calls)
    np.testing.assert_array_equal(evaluator.calls[0], [a, b])
    np.testing.assert_array_equal(evaluator.calls[1], [c] if shared else [b, c])
    assert sum(map(len, evaluator.calls)) == (3 if shared else 4)


def _mean_and_offset(rows: np.ndarray) -> dict[str, np.ndarray]:
    mean = rows.reshape(len(rows), -1).mean(axis=1)
    return {"mean": mean, "offset": 5 + 2 * mean}


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("image", [False, True])
def test_views_center_independently_and_preserve_precomputed_values(tmp_path, *, normalize, image):
    if image:
        source = image_outputs(
            np.ones((1, 2, 3), dtype=np.uint8),
            _mean_and_offset,
            regions=np.array([[0, 1]]),
            fill="black",
            normalize=normalize,
        )
    else:
        source = GameOutputs(2, _mean_and_offset, normalize=normalize)

    mean = source.for_output("mean")
    mean.precompute()
    assert mean.normalization_value == 0
    offset = source.for_output("offset")
    assert not offset.precomputed
    assert offset.empty_value == 5
    assert offset.original_model_output == 7
    assert offset.normalization_value == (5 if normalize else 0)

    masks = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    raw = np.array([5, 6, 6, 7])
    np.testing.assert_array_equal(offset.value_function(masks), raw)
    offset.precompute()
    source.clear_cache()
    assert not source.for_output("offset").precomputed
    assert mean.n_values_stored == offset.n_values_stored == 4
    np.testing.assert_array_equal(mean(masks), [0, 0.5, 0.5, 1])
    expected = raw - (5 if normalize else 0)
    np.testing.assert_array_equal(offset(masks), expected)
    assert offset[()] == 5
    path = tmp_path / "offset.json"
    offset.save_values(path)
    np.testing.assert_array_equal(Game.load(path)(masks), expected)


def test_partial_precomputation_is_local_to_one_view():
    source = GameOutputs(3, _Scores())
    a = source.for_output("cost")
    a.precompute(coalitions=np.array([[1, 0, 0]]))
    assert a[(0,)] == 6
    with pytest.raises(KeyError, match="not stored"):
        a((1,))
    fresh = source.for_output("cost")
    assert fresh((1,))[0] == 2
    assert source.for_output("size")((1,))[0] == 1


def test_precompute_failure_preserves_baseline_and_allows_retry():
    def evaluator(masks):
        if fail:
            msg = "model failed"
            raise RuntimeError(msg)
        return _mean_and_offset(masks)

    fail = False
    source = GameOutputs(2, evaluator)
    game = source.for_output("offset")
    fail = True
    with pytest.raises(RuntimeError, match="model failed"):
        game.precompute()
    assert not game.precomputed
    assert game.normalization_value == 5
    fail = False
    game.precompute()
    query: list[tuple[int, ...]] = [(), (0,), (0, 1)]
    np.testing.assert_array_equal(game(query), [0, 1, 2])


def test_lru_hits_refresh_recency_and_clear_invalidates_all_views():
    evaluator = _Scores()
    source = GameOutputs(3, evaluator, cache_size=2)
    size = source.for_output("size")
    cost = source.for_output("cost")
    evaluator.calls.clear()
    a, b, c = np.eye(3, dtype=bool)
    np.testing.assert_array_equal(cost(np.array([a, b, a])), [1, 2, 1])
    size(c)  # B is least recently used.
    size(a)
    assert len(evaluator.calls) == 2
    np.testing.assert_array_equal(cost(np.array([a, b, c])), [1, 2, 4])
    np.testing.assert_array_equal(evaluator.calls[-1], [b])
    source.clear_cache()
    size(c)
    cost(c)
    assert len(evaluator.calls) == 4


def test_zero_cache_still_deduplicates_within_a_call():
    evaluator = _Scores()
    game = GameOutputs(3, evaluator, cache_size=0).for_output("cost")
    evaluator.calls.clear()
    query: list[tuple[int, ...]] = [(1,), (1,), (2,), (1,)]
    for _ in range(2):
        np.testing.assert_array_equal(game(query), [2, 2, 4, 2])
    assert [len(call) for call in evaluator.calls] == [2, 2]


def test_views_survive_serialization_and_share_a_worker_local_cache():
    evaluator = _Scores()
    source = GameOutputs(3, evaluator)
    cost = source.for_output("cost")
    size = source.for_output("size")
    cost((0, 2))
    evaluator.calls.clear()
    restored_cost, restored_size, worker = pickle.loads(pickle.dumps((cost, size, evaluator)))
    assert restored_cost((0, 2))[0] == 5
    assert restored_size((0, 2))[0] == 2
    assert len(worker.calls) == 1
    assert not evaluator.calls


def test_concurrent_views_preserve_output_identity_and_share_misses():
    evaluator = _Scores()
    source = GameOutputs(3, evaluator)
    size = source.for_output("size")
    cost = source.for_output("cost")
    evaluator.calls.clear()
    start = Barrier(4, timeout=5)

    def evaluate(game):
        start.wait()
        return game([(2,), (0, 1), (2,)])

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(evaluate, [cost, size, cost, size]))
    np.testing.assert_array_equal(results, [[4, 3, 4], [1, 2, 1]] * 2)
    assert len(evaluator.calls) == 1


def test_clear_waits_for_a_pending_batch_before_another_view_queries_it():
    evaluating, resume, clearing = Event(), Event(), Event()
    evaluator = _Scores()

    def evaluate(masks):
        if len(masks) == 1:
            evaluating.set()
            assert resume.wait(timeout=5)
        return evaluator(masks)

    source = GameOutputs(3, evaluate)
    cost, size = source.for_output("cost"), source.for_output("size")
    evaluator.calls.clear()

    def clear():
        clearing.set()
        source.clear_cache()

    with ThreadPoolExecutor(max_workers=2) as pool:
        read = pool.submit(cost, (0, 2))
        try:
            assert evaluating.wait(timeout=5)
            pending = pool.submit(clear)
            assert clearing.wait(timeout=5)
        finally:
            resume.set()
        assert read.result(timeout=5)[0] == 5
        pending.result(timeout=5)
    assert size((0, 2))[0] == 2
    assert len(evaluator.calls) == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_players": 0},
        {"n_players": True},
        {"n_players": 2.5},
        {"cache_size": -1},
        {"cache_size": True},
        {"cache_size": 0.5},
        {"outputs": ()},
        {"outputs": "cost"},
        {"outputs": ("cost", "cost")},
        {"outputs": ("size", " ")},
        {"outputs": (1,)},
    ],
)
def test_invalid_configuration_precedes_inference(kwargs):
    evaluator = _Scores()
    options = kwargs.copy()
    options.setdefault("n_players", 3)
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        GameOutputs(evaluator=evaluator, **options)
    assert not evaluator.calls


@pytest.mark.parametrize(("evaluator", "error"), [(3, "callable"), (np.asarray, "mapping")])
def test_evaluator_must_be_callable_and_return_a_mapping(evaluator, error):
    with pytest.raises(TypeError, match=error):
        GameOutputs(2, evaluator).for_output("mean")


def test_unknown_names_fail_before_inference_with_a_declared_or_learned_schema():
    evaluator = _Scores()
    names = ["size", "cost"]
    declared = GameOutputs(3, evaluator, outputs=names)
    inferred = GameOutputs(3, evaluator)
    names.append("missing")
    with pytest.raises(ValueError, match=r"missing.*unavailable"):
        declared.for_output("missing")
    with pytest.raises(ValueError, match="nonempty string"):
        inferred.for_output(" ")
    assert not evaluator.calls
    for source in (declared, inferred):
        game = source.for_output("cost")
        source.clear_cache()
        before = len(evaluator.calls)
        with pytest.raises(ValueError, match=r"missing.*unavailable"):
            source.for_output("missing")
        assert len(evaluator.calls) == before
        assert game((0,))[0] == 1


@pytest.mark.parametrize(
    "invalid",
    [
        np.array([1.0, np.nan]),
        np.array([np.inf, 2]),
        np.array([1j, 2j]),
        np.array(["1", "2"]),
        np.array([True, False]),
        np.array([1, 2], dtype=object),
        np.ma.array([1, 2], mask=[False, True]),
        np.array([[1], [2]]),
        np.array([1]),
        1,
    ],
)
def test_bad_unselected_vector_cannot_publish_partial_rows(invalid):
    calls = []

    def evaluate(masks):
        calls.append(masks.copy())
        if len(calls) == 2:
            return {"a": np.array([50, 60]), "b": invalid}
        return {"a": masks @ np.array([1, 2]), "b": masks.sum(1)}

    game = GameOutputs(2, evaluate).for_output("a")
    masks = np.eye(2, dtype=bool)
    with pytest.raises(ValueError, match="'b'"):
        game(masks)
    np.testing.assert_array_equal(game(masks[::-1]), [2, 1])
    np.testing.assert_array_equal(calls[-1], masks[::-1])


def test_failed_first_result_does_not_fix_schema_and_later_keys_must_match():
    replies = iter(
        [
            {},
            {"bad": np.array([np.nan, 2])},
            {" ": np.ones(2)},
            {"x": np.array([1, 2]), "y": np.array([3, 4])},
            {"x": np.array([5])},
            {"x": np.array([5]), "y": np.array([6]), "z": np.array([7])},
            {"y": np.array([6]), "x": np.array([5])},
        ]
    )
    source = GameOutputs(2, lambda _: next(replies), normalize=False)
    for _ in range(3):
        with pytest.raises(ValueError):
            source.for_output("x")
    game = source.for_output("x")
    for _ in range(2):
        with pytest.raises(ValueError, match="Expected outputs"):
            game((0,))
    assert game((0,))[0] == 5
    assert source.for_output("y")((0,))[0] == 6


def test_unknown_first_request_learns_the_schema_without_an_extra_probe():
    evaluator = _Scores()
    source = GameOutputs(3, evaluator)
    for _ in range(2):
        with pytest.raises(ValueError, match=r"absent.*unavailable"):
            source.for_output("absent")
    assert len(evaluator.calls) == 1


def test_value_function_accepts_binary_vectors_and_rejects_malformed_masks():
    game = GameOutputs(3, _Scores()).for_output("cost")
    np.testing.assert_array_equal(game.value_function(np.array([1.0, 0, 1])), [10])
    assert game.value_function(np.empty((0, 3), dtype=bool)).shape == (0,)
    with pytest.raises(ValueError, match="3 columns"):
        game.value_function(np.zeros((1, 4), dtype=bool))
    for masks in (np.array([2, 0, 1]), np.ma.array([1, 0, 1], mask=[True, False, False])):
        with pytest.raises(ValueError, match="binary"):
            game.value_function(masks)


def test_exact_values_and_pair_term_match_closed_form_for_opposing_contributions():
    def evaluate(masks):
        x, y = masks.T
        first = 0.2 + 0.6 * (x & ~y)
        return {"first": first, "second": 1 - first}

    games = GameOutputs(2, evaluate, normalize=False)
    for name, baseline, sign in (("first", 0.2, 1), ("second", 0.8, -1)):
        exact = ExactComputer(games.for_output(name))
        singles = exact(index="SV", order=1)
        pair = exact(index="k-SII", order=2)
        assert singles.baseline_value == pytest.approx(baseline, abs=1e-12)
        assert singles[(0,)] == pytest.approx(0.3 * sign, abs=1e-12)
        assert singles[(1,)] == pytest.approx(-0.3 * sign, abs=1e-12)
        assert pair[(0, 1)] == pytest.approx(-0.6 * sign, abs=1e-12)
