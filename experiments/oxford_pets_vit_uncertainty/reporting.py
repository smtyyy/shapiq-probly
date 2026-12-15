"""Library-backed figures and reproducible exports for the Oxford ViT comparison."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from importlib.metadata import version
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiments._shared.regions import exact_plot_values
from experiments._shared.runtime import digest, package_versions, source_digest

from shapiq.plot import interaction_heatmap_plot, region_attribution_plot

from .helpers import MODES, OUTPUTS, quality_coalitions

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from experiments._shared.oxford import PreparedData
    from experiments._shared.runtime import RuntimeInfo
    from matplotlib.figure import Figure

    from .helpers import Config, Explanation, FittedHeads


def score_limits(explanations: Sequence[Explanation]) -> dict[str, float]:
    """Share signed color limits across images and strategies; TU and AU also share units."""
    limits = {
        short: max(
            float(np.abs(item.exact[short]["SV"].get_n_order_values(1)).max())
            for item in explanations
        )
        for short in OUTPUTS
    }
    limits["TU"] = limits["AU"] = max(limits["TU"], limits["AU"])
    for short in ("AU", "EU"):
        limits[f"{short}_pairs"] = max(
            float(np.abs(item.exact[short]["k-SII"].get_n_order_values(2)).max())
            for item in explanations
        )
    return {name: max(limit, 1e-12) for name, limit in limits.items()}


def plot_explanations(
    explanations: Sequence[Explanation], classes: Sequence[str], limits: Mapping[str, float]
) -> Figure:
    """Compare all four outputs under three interventions for one fixed image and target."""
    fig, axes = plt.subplots(3, 5, figsize=(18, 11), layout="constrained")
    first = explanations[0]
    fig.suptitle(
        f"{first.image_id}\nTrue: {classes[first.true_class]} | Fixed target: {classes[first.target]}",
        fontsize=13,
    )
    for row, item in enumerate(explanations):
        region_attribution_plot(
            exact_plot_values(item.exact["P"]["SV"], 1),
            item.bound.regions,
            image=item.bound.image,
            ax=axes[row, 0],
            show_region_ids=True,
            overlay_alpha=0,
            colorbar=False,
        )
        axes[row, 0].set_title(f"{item.mode} · same regions")
        for column, short in enumerate(OUTPUTS, start=1):
            region_attribution_plot(
                exact_plot_values(item.exact[short]["SV"], 1),
                item.bound.regions,
                ax=axes[row, column],
                max_score=limits[short],
                colorbar_label="Shapley contribution [Δp]"
                if short == "P"
                else "Shapley contribution [nats]",
            )
            axes[row, column].set_title(
                f"{short}: empty {item.scores[short][0]:.3g}\nfull {item.scores[short][-1]:.3g}",
                fontsize=10,
            )
    return fig


def plot_interactions(explanations: Sequence[Explanation], limits: Mapping[str, float]) -> Figure:
    """Use common pair scales per uncertainty measure across all three interventions."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    for row, short in enumerate(("AU", "EU")):
        for ax, item in zip(axes[row], explanations, strict=True):
            interaction_heatmap_plot(
                exact_plot_values(item.exact[short]["k-SII"], 2),
                ax=ax,
                max_score=limits[f"{short}_pairs"],
                colorbar_label=f"{short} pair interaction [nats]",
            )
            ax.set_title(f"{item.mode} · {short}")
    fig.suptitle(f"{explanations[0].image_id} · order-two k-SII")
    return fig


_MODE_LINES = {"blur": "-", "mask": ":", "remove": "-."}


def plot_quality(quality: pd.DataFrame) -> Figure:
    """Separate partial-input quality and encoder cost at each visible patch fraction."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    grouped = quality.groupby(["mode", "visible_fraction"], sort=True).mean(numeric_only=True)
    total_regions = int(quality["visible_count"].max())
    for ax, metric, label in zip(
        axes.flat,
        ("nll", "brier", "teacher_l1", "encoder_s_per_coalition"),
        (
            "NLL to original label [nats]",
            "Multiclass Brier loss",
            "L1 to full-image teacher",
            "Post-bind encoder time per coalition [s]",
        ),
        strict=True,
    ):
        for mode in MODES:
            values = grouped.loc[mode]
            ax.plot(
                values.index,
                values[metric],
                marker="o",
                linestyle=_MODE_LINES[mode],
                label=mode,
                clip_on=False,
                zorder=3,
            )
        ax.set(xlabel="Visible region fraction", ylabel=label)
        ax.set_xticks(
            np.arange(total_regions + 1) / total_regions,
            [f"{i}/{total_regions}" for i in range(total_regions + 1)],
        )
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(MODES))
    timing_source = (
        "cached timings"
        if quality["timing_source"].iloc[0] == "cached previous measurement"
        else "timings measured this run"
    )
    fig.suptitle(f"Separate seeded test set · shared masks · {timing_source}")
    mask_counts = quality.groupby(["mode", "image_id", "visible_count"]).size()
    if mask_counts.min() != mask_counts.max():
        axes[1, 1].set_title("Endpoints use one mask per call", fontsize=10)
    return fig


def plot_approximation(benchmarks: pd.DataFrame) -> Figure:
    """Display EU approximation error; all other outputs remain in the full benchmark CSV."""
    errors = benchmarks.loc[benchmarks["output"] == "EU"]
    means = errors.groupby(["index", "mode", "budget"])["mse"].mean()
    cutoff = 1e-14
    upper_limit = max(cutoff, 5 * float(means.max()))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained", sharey=True)
    for ax, index in zip(axes, ("SV", "k-SII"), strict=True):
        for mode in MODES:
            grouped = means.loc[index, mode]
            ax.plot(
                grouped.index,
                grouped.to_numpy(),
                marker="o",
                linestyle=_MODE_LINES[mode],
                label=mode,
                clip_on=False,
                zorder=3,
            )
        ax.set(title=index, xlabel="Coalition budget")
        ax.set_xticks(sorted(errors["budget"].unique()))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("EU error [MSE in nats²]")
    axes[0].set_yscale("symlog", linthresh=cutoff)
    axes[0].set_ylim(0, upper_limit)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(MODES))
    fig.suptitle("EU approximation error · linear below 10⁻¹⁴, logarithmic above")
    return fig


def export_results(
    topic: Path,
    data: PreparedData,
    config: Config,
    runtime: RuntimeInfo,
    heads: FittedHeads,
    selected: Sequence[int],
    quality_indices: Sequence[int],
    explanations: Sequence[Explanation],
    quality: pd.DataFrame,
    benchmarks: pd.DataFrame,
    feature_fingerprints: Mapping[str, str],
) -> pd.DataFrame:
    """Save canonical games, official InteractionValues JSON, paired masks, and provenance."""
    output = topic / "outputs"
    (output / "games").mkdir(parents=True, exist_ok=True)
    (output / "interactions").mkdir(parents=True, exist_ok=True)
    rows = []
    for item in explanations:
        key = f"{item.image_id}_{item.mode}"
        np.savez_compressed(
            output / "games" / f"{key}.npz",
            coalitions=item.table.coalitions,
            image=item.bound.image,
            target_class=np.array(item.target),
            true_class=np.array(item.true_class),
            regions=item.bound.regions,
            values_P=item.scores["P"],
            values_TU=item.scores["TU"],
            values_AU=item.scores["AU"],
            values_EU=item.scores["EU"],
        )
        for short, indices in item.exact.items():
            for index, values in indices.items():
                values.to_json_file(
                    output / "interactions" / f"{key}_{short}_{index}.json",
                    desc="Raw Oxford ViT region game; entropy in nats",
                    image_id=item.image_id,
                    mode=item.mode,
                    output=short,
                    target_class=item.target,
                    true_class=item.true_class,
                    model_revision=config.model_revision,
                    head_fingerprint=heads.fingerprint,
                )
        row: dict[str, object] = {
            "image_id": item.image_id,
            "mode": item.mode,
            "target_class": item.target,
            "target_name": data["classes"][item.target],
            "true_class": item.true_class,
            "true_name": data["classes"][item.true_class],
            "encoder_s_original": item.table.encoder_s,
            "cache_lookup_s": item.table.lookup_s,
            "features_from_cache": item.table.loaded_from_cache,
            "head_quantification_s": item.head_quantification_s,
        }
        for short, values in item.scores.items():
            row[f"{short}_empty"] = float(values[0])
            row[f"{short}_full"] = float(values[-1])
        rows.append(row)
    np.save(output / "quality_coalitions.npy", quality_coalitions(config))
    quality.to_csv(output / "quality_metrics.csv", index=False)
    benchmarks.to_csv(output / "approximation_benchmark.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(output / "game_summary.csv", index=False)
    versions = package_versions()
    versions["transformers"] = version("transformers")
    versions["reporting_source"] = hashlib.sha256((topic / "reporting.py").read_bytes()).hexdigest()
    versions["experiment_source"] = source_digest(topic)
    versions["notebook_source"] = hashlib.sha256(
        (topic / "oxford_pets_vit_uncertainty.ipynb").read_bytes()
    ).hexdigest()
    report = {
        "config": asdict(config),
        "runtime": asdict(runtime),
        "versions": versions,
        "classes": data["classes"],
        "units": {"P_raw": "probability", "P_attribution": "delta p", "TU_AU_EU": "nats"},
        "head_fingerprint": heads.fingerprint,
        "head_selected_epochs": [head["best_epoch"] for head in heads.checkpoints],
        "head_cache_reused": heads.loaded_from_cache,
        "feature_fingerprints": dict(feature_fingerprints),
        "train_ids": [data["identities"]["trainval"][i] for i in data["train"].tolist()],
        "validation_ids": [data["identities"]["trainval"][i] for i in data["validation"].tolist()],
        "explanation_ids": [data["identities"]["test"][i] for i in selected],
        "quality_ids": [data["identities"]["test"][i] for i in quality_indices],
        "quality_coalition_digest": digest(quality_coalitions(config).astype(int).tolist()),
        "summary": rows,
        "timing_note": "Original post-bind encoder measurements are retained in caches; current cache lookup and head quantification are separate. Quality timing_source identifies reused measurements. Approximation runtime evaluates cached scalar games.",
    }
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    return table
