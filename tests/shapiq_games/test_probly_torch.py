"""Finite MC Dropout is deterministic without leaking model or RNG state."""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from threading import Event, RLock, current_thread
from typing import TYPE_CHECKING

import numpy as np
import pytest

from shapiq_games.probly import ProblyGame, ProblyPredictor, _context, torch_cpu_context

if TYPE_CHECKING:
    from torch import Tensor

torch = pytest.importorskip("torch")
pytest.importorskip("probly")

from probly.representer import Sampler  # noqa: E402
from probly.transformation import cast  # noqa: E402


def _model_and_predictor(seed=17, *, member_ids=None):
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator(device="cpu").manual_seed(1).get_state())
        model = torch.nn.Sequential(
            torch.nn.Linear(3, 8),
            torch.nn.BatchNorm1d(8),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(8, 2),
        )
    model.train()
    model[1].eval()
    sampler = Sampler(cast(model, predictor_type="logit_classifier"), num_samples=12, sample_axis=0)
    predictor = ProblyPredictor(
        sampler,
        output="epistemic",
        class_index=0,
        member_ids=member_ids,
        preprocess=lambda x: torch.as_tensor(x, dtype=torch.float32),
        evaluation_context=torch_cpu_context(model),
        random_state=seed,
    )
    return model, predictor


def _coalitions():
    return np.array([[bool(mask & (1 << player)) for player in range(3)] for mask in range(8)])


def test_context_requires_a_cpu_module_including_buffers():
    with pytest.raises(TypeError, match=r"torch\.nn\.Module"):
        torch_cpu_context(object())
    model = torch.nn.Identity()
    context = torch_cpu_context(model)
    model.register_buffer("offset", torch.empty(1, device="meta"))
    with pytest.raises(ValueError, match="CPU models only"), context(0):
        pytest.fail("Evaluation should not start after moving a buffer off the CPU.")
    with pytest.raises(ValueError, match="CPU models only"):
        torch_cpu_context(model)


def test_complex_torch_output_cannot_lose_its_imaginary_component():
    predictor = ProblyPredictor(torch.as_tensor, quantifier={"total": lambda t: t[:, 0]})
    with pytest.raises(ValueError, match="real numbers"):
        predictor(np.array([[0.5 + 2j]]))


def test_mc_dropout_uses_fixed_draws_across_batches_order_and_fresh_models():
    _, predictor = _model_and_predictor()
    _, fresh = _model_and_predictor()
    x = _coalitions()
    expected = predictor(x)
    chunks = np.concatenate([predictor(x[:2]), predictor(x[2:5]), predictor(x[5:])])
    permutation = np.array([7, 0, 3, 1, 6, 2, 5, 4])
    np.testing.assert_array_equal(chunks, expected)
    np.testing.assert_array_equal(fresh(x[permutation])[np.argsort(permutation)], expected)
    np.testing.assert_array_equal(predictor(x), expected)
    assert np.any(expected > 0)


def test_mc_dropout_game_scores_survive_cache_changes():
    _, predictor = _model_and_predictor()
    _, fresh = _model_and_predictor()
    coalitions = _coalitions()
    game = ProblyGame(3, predictor, cache_size=1)
    values = game(coalitions)
    game.clear_cache()
    np.testing.assert_array_equal(game(coalitions[::-1])[::-1], values)
    np.testing.assert_array_equal(ProblyGame(3, fresh, cache_size=0)(coalitions), values)


@pytest.mark.parametrize("cache_size", [0, 8])
def test_cpu_autocast_cannot_change_centered_scores_or_poison_the_cache(cache_size):
    _, predictor = _model_and_predictor()
    coalitions = _coalitions()
    game = ProblyGame(3, predictor, normalize=True, cache_size=cache_size)
    expected = game(coalitions)
    assert expected[0] == 0
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        np.testing.assert_array_equal(game(coalitions), expected)
        game.clear_cache()
        np.testing.assert_array_equal(game(coalitions), expected)
        assert torch.is_autocast_enabled("cpu")
    np.testing.assert_array_equal(game(coalitions), expected)
    game.clear_cache()
    np.testing.assert_array_equal(game(coalitions), expected)


def test_mc_dropout_seed_changes_finite_sample_without_changing_model():
    model, predictor = _model_and_predictor(seed=17)
    other_model, other = _model_and_predictor(seed=18)
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, other_model.state_dict()[name], rtol=0, atol=0)
    assert np.max(np.abs(predictor(_coalitions()) - other(_coalitions()))) > 1e-7


def test_torch_context_preserves_mixed_training_flags_buffers_and_external_rngs():
    model, predictor = _model_and_predictor()
    flags = [module.training for module in model.modules()]
    state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    torch_state = torch.get_rng_state().clone()
    numpy_state = np.random.get_state()
    python_state = random.getstate()

    predictor(_coalitions())

    assert [module.training for module in model.modules()] == flags
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, state[name], rtol=0, atol=0)
    torch.testing.assert_close(torch.get_rng_state(), torch_state, rtol=0, atol=0)
    after_numpy = np.random.get_state()
    assert numpy_state[0] == after_numpy[0]
    np.testing.assert_array_equal(numpy_state[1], after_numpy[1])
    assert numpy_state[2:] == after_numpy[2:]
    assert random.getstate() == python_state


def test_torch_context_restores_rng_and_module_flags_when_quantification_raises():
    model, predictor = _model_and_predictor()
    flags = [module.training for module in model.modules()]
    rng = torch.get_rng_state().clone()

    def fail(representation):
        message = "intentional quantification failure"
        raise RuntimeError(message)

    broken = ProblyPredictor(
        predictor.represent,
        quantifier=fail,
        evaluation_context=torch_cpu_context(model),
        random_state=19,
    )
    with pytest.raises(RuntimeError, match="intentional quantification failure"):
        broken(np.ones((1, 3)))

    assert [module.training for module in model.modules()] == flags
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)


def test_torch_context_uses_eval_mode_and_temporarily_disables_gradients():
    model, _ = _model_and_predictor()
    flags = [module.training for module in model.modules()]
    with torch.enable_grad(), torch_cpu_context(model)(23):
        assert not any(module.training for module in model.modules())
        assert not torch.is_grad_enabled()
    assert torch.is_grad_enabled()
    assert [module.training for module in model.modules()] == flags


def test_torch_context_keeps_rng_isolated_across_models_and_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_thread = current_thread()
    worker_attempted_entry = Event()
    worker_entered_early = Event()
    lock = RLock()

    class ObservedLock:
        def __enter__(self) -> None:
            if current_thread() is not main_thread:
                # Observe the competing acquisition while the first context is still open.
                if lock.acquire(blocking=False):
                    worker_entered_early.set()
                    lock.release()
                worker_attempted_entry.set()
            lock.acquire()

        def __exit__(self, *_: object) -> None:
            lock.release()

    monkeypatch.setattr(_context, "_TORCH_CPU_EVALUATION_LOCK", ObservedLock(), raising=False)
    first_model, second_model = torch.nn.Dropout(0.5), torch.nn.Dropout(0.5)
    first_context = torch_cpu_context(first_model)
    second_context = torch_cpu_context(second_model)
    cpu_rng = torch.get_rng_state()

    def draw_from_second_context() -> Tensor:
        with second_context(19):
            worker_entered_early.set()
            worker_attempted_entry.set()
            return torch.rand(3)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with first_context(23):
            future = pool.submit(draw_from_second_context)
            assert worker_attempted_entry.wait(timeout=5)
            assert not worker_entered_early.is_set()
            first = torch.rand(3)
        second = future.result(timeout=5)

    torch.testing.assert_close(first, torch.rand(3, generator=torch.Generator().manual_seed(23)))
    torch.testing.assert_close(second, torch.rand(3, generator=torch.Generator().manual_seed(19)))
    torch.testing.assert_close(torch.get_rng_state(), cpu_rng, rtol=0, atol=0)
    assert first_model.training and second_model.training


def test_each_dropout_draw_survives_reordering_duplicates_and_cache_changes():
    ids = tuple(f"draw-{index}" for index in range(12))
    _, predictor = _model_and_predictor(member_ids=ids)
    rows = _coalitions()
    game = ProblyGame(3, predictor, normalize=False, cache_size=8)
    expected = predictor.evaluate_outputs(rows)
    order = np.array([3, 5, 0, 3, 6, 2, 1, 7, 4])
    for measure in ("entropy", "probability"):
        individual = []
        for member in ids:
            view = game.for_output(measure, member=member)
            key = predictor.output_key(measure, member=member)
            values = np.concatenate([view(rows[order[:3]]), view(rows[order[3:]])])
            np.testing.assert_array_equal(values, expected[key][order])
            individual.append(values)
        aggregate = "aleatoric" if measure == "entropy" else "probability"
        np.testing.assert_allclose(
            np.mean(individual, axis=0), expected[aggregate][order], atol=1e-6
        )
        game.clear_cache()
    assert np.ptp(individual, axis=0).max() > 0
