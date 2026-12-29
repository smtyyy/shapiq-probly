"""Member plots compare signed observations on an aligned scale."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

import shapiq
from shapiq import InteractionValues, summarize_explanations
from shapiq.plot import member_plot


@pytest.fixture
def members():
    return {
        key: InteractionValues(
            np.array([offset, -offset]),
            index="SV",
            n_players=2,
            min_order=1,
            max_order=1,
            baseline_value=baseline,
        )
        for key, offset, baseline in (("one", 1.0, 0.2), ("two", 3.0, 0.8))
    }


@pytest.fixture
def pairs():
    return {
        key: InteractionValues(
            np.array([offset]),
            index="k-SII",
            n_players=2,
            min_order=2,
            max_order=2,
            baseline_value=baseline,
        )
        for key, offset, baseline in (("two", 0.6, 0.8), ("one", -0.6, 0.2))
    }


def _observations(ax):
    handles, names = ax.get_legend_handles_labels()
    return {name: h.get_offsets()[:, 0] for name, h in zip(names, handles, strict=True)}


def test_member_plot_signed_observations_and_population_spread(members):
    assert shapiq.member_plot is member_plot
    fig, ax = plt.subplots()
    try:
        assert member_plot(members, terms=[(1,), (0,)], feature_names=["X", "Y"], ax=ax) is ax
        points = _observations(ax)
        np.testing.assert_array_equal(points["one"], [-1, 1])
        np.testing.assert_array_equal(points["two"], [-3, 3])
        np.testing.assert_array_equal(points["Mean"], [-2, 2])
        assert [label.get_text().split() for label in ax.get_yticklabels()] == [
            ["Y", "SD", "1"],
            ["X", "SD", "1"],
        ]
        left, right = ax.get_xlim()
        assert -left == right > 3
    finally:
        plt.close(fig)


@pytest.mark.parametrize("use_summary", [False, True])
def test_member_plot_matches_ids_across_indices(members, pairs, use_summary):
    if use_summary:
        summary = summarize_explanations(members)
        pairs = summarize_explanations(pairs)
        members["one"][(0,)] = 100
    else:
        summary = members
    ax = member_plot(summary, pairs=pairs, terms=[(0, 1), (0,)], show=False)
    assert ax is not None
    try:
        points = _observations(ax)
        np.testing.assert_array_equal(points["one"], [-0.6, 1.0])
        np.testing.assert_array_equal(points["two"], [0.6, 3.0])
        np.testing.assert_array_equal(points["Mean"], [0, 2.0])
        assert [label.get_text().split() for label in ax.get_yticklabels()] == [
            ["k-SII", "0", "x", "1", "SD", "0.6"],
            ["SV", "0", "SD", "1"],
        ]
    finally:
        plt.close()


def test_member_plot_requires_matching_members_players_and_baselines(members, pairs):
    with pytest.raises(ValueError, match="second-order"):
        member_plot(members, pairs=members)
    with pytest.raises(ValueError, match="same members"):
        member_plot({"one": members["one"]}, pairs=pairs)
    pairs["one"].baseline_value = 0.8
    with pytest.raises(ValueError, match="baselines"):
        member_plot(members, pairs=pairs)


@pytest.mark.parametrize("terms", [[(True,)], [(1.0,)], [(0,), (0,)], [(0, 1)], [()], []])
def test_member_plot_rejects_unobserved_terms_and_ambiguous_indices(members, terms):
    with pytest.raises(ValueError, match="distinct"):
        member_plot(members, terms=terms)


def test_member_plot_checks_feature_names_and_missing_terms(members):
    with pytest.raises(ValueError, match="feature names"):
        member_plot(members, feature_names=["only one"])
    members["one"].sparsify(threshold=2)
    with pytest.raises(ValueError, match="Missing terms"):
        member_plot(members)


def test_member_plot_can_display_just_the_members(members, monkeypatch):
    fig, ax = plt.subplots()
    calls = []
    monkeypatch.setattr(plt, "show", lambda: calls.append(True))
    try:
        assert member_plot(members, show_mean=False, show_std=False, ax=ax, show=True) is None
        assert calls == [True]
        assert set(_observations(ax)) == set(members)
        assert [label.get_text() for label in ax.get_yticklabels()] == ["0", "1"]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("count", [1, 3, 12])
def test_member_plot_all_zero_scores_keep_a_finite_centered_axis(count):
    members = {
        str(i): InteractionValues.from_first_order_array(np.zeros(2), "SV") for i in range(count)
    }
    ax = member_plot(members)
    assert ax is not None
    try:
        left, right = ax.get_xlim()
        assert np.isfinite(left) and -left == right > 0
        assert [label.get_text().split()[-1] for label in ax.get_yticklabels()] == ["0", "0"]
        assert ("Mean" in _observations(ax)) == (count > 1)
    finally:
        plt.close()
