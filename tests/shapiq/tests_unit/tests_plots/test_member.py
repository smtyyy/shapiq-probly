"""The general member plot accepts individual explanations without probly."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

import shapiq
from shapiq.plot import member_plot


@pytest.fixture
def members():
    return {
        key: shapiq.InteractionValues(
            {(0,): offset, (1,): -offset}, index="SV", n_players=2, min_order=1, max_order=1
        )
        for key, offset in (("one", 1.0), ("two", 3.0))
    }


def test_member_plot_signed_observations_and_population_spread(members):
    assert shapiq.member_plot is member_plot
    fig, ax = plt.subplots()
    try:
        member_plot(members, terms=[(1,), (0,)], feature_names=["X", "Y"], ax=ax)
        positions = [artist.get_offsets()[:, 0] for artist in ax.collections]
        np.testing.assert_array_equal(positions, [[-1, 1], [-3, 3], [-2, 2]])
        assert [label.get_text().split() for label in ax.get_yticklabels()] == [
            ["Y", "SD", "1"],
            ["X", "SD", "1"],
        ]
    finally:
        plt.close(fig)


def test_member_plot_rejects_unobserved_terms_and_ambiguous_indices(members):
    for terms in ([(True,)], [(1.0,)], [(0,), (0,)], [(0, 1)], []):
        with pytest.raises(ValueError, match="distinct"):
            member_plot(members, terms=terms)
    with pytest.raises(ValueError, match="feature names"):
        member_plot(members, feature_names=["only one"])
    members["one"].sparsify(threshold=2)
    with pytest.raises(ValueError, match="Missing terms"):
        member_plot(members)


def test_member_plot_can_display_just_the_members(members):
    fig, ax = plt.subplots()
    try:
        member_plot(members, show_mean=False, show_std=False, ax=ax)
        assert len(ax.collections) == 2
        assert [label.get_text() for label in ax.get_yticklabels()] == ["0", "1"]
    finally:
        plt.close(fig)
