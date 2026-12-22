"""Library-backed figures and reproducible exports for the Oxford ViT comparison."""

from __future__ import annotations

import json
from dataclasses import asdict
from importlib.metadata import version
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiments._shared.regions import coalition_rows, exact_plot_values
from experiments._shared.runtime import digest, notebook_digest, package_versions, source_digest
from matplotlib.ticker import MaxNLocator

from shapiq.plot import interaction_heatmap_plot, region_attribution_plot

from .helpers import OUTPUTS, quality_coalitions
from .training import encoder_identity, training_indices

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from experiments._shared.oxford import PreparedData
    from experiments._shared.runtime import RuntimeInfo
    from matplotlib.figure import Figure

    from .helpers import Explanation
    from .training import Config, Coverage, FittedHeads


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
    fig, axes = plt.subplots(
        len(explanations),
        5,
        squeeze=False,
        figsize=(14, 3.0 * len(explanations) + 1.7),
        layout="constrained",
    )
    first = explanations[0]
    fig.suptitle(
        f"{first.image_id} · {first.coverage} · {first.method}\nTrue: {classes[first.true_class]} | Fixed target: {classes[first.target]}",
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
        axes[row, 0].set_title(f"{item.mode} · region IDs")
        for column, short in enumerate(OUTPUTS, start=1):
            region_attribution_plot(
                exact_plot_values(item.exact[short]["SV"], 1),
                item.bound.regions,
                ax=axes[row, column],
                max_score=limits[short],
                colorbar=False,
            )
            axes[row, column].set_title(
                f"{short}: empty {item.scores[short][0]:.3g}\nfull {item.scores[short][-1]:.3g}",
                fontsize=10,
            )
    for column, short in enumerate(OUTPUTS, start=1):
        unit = "Δp" if short == "P" else "nats"
        fig.colorbar(
            axes[0, column].images[0],
            ax=axes[:, column].tolist(),
            label=f"{short} contribution [{unit}]",
            location="bottom",
            shrink=0.93,
            ticks=MaxNLocator(nbins=4),
        )
    return fig


def plot_interactions(explanations: Sequence[Explanation], limits: Mapping[str, float]) -> Figure:
    """Use common pair scales per uncertainty measure across all three interventions."""
    fig, axes = plt.subplots(
        2,
        len(explanations) + 1,
        figsize=(3.6 * (len(explanations) + 1) + 0.8, 7.5),
        layout="constrained",
    )
    for row, short in enumerate(("AU", "EU")):
        reference = explanations[0]
        region_attribution_plot(
            exact_plot_values(reference.exact[short]["SV"], 1),
            reference.bound.regions,
            image=reference.bound.image,
            show_region_ids=True,
            overlay_alpha=0,
            ax=axes[row, 0],
            colorbar=False,
        )
        axes[row, 0].set_title("Region IDs")
        for ax, item in zip(axes[row, 1:], explanations, strict=True):
            interaction_heatmap_plot(
                exact_plot_values(item.exact[short]["k-SII"], 2),
                ax=ax,
                max_score=limits[f"{short}_pairs"],
                colorbar=False,
            )
            ax.set_title(f"{item.mode} · {short}")
        fig.colorbar(
            axes[row, 1].images[0],
            ax=axes[row, 1:].tolist(),
            label=f"{short} pair interaction [nats]",
            shrink=0.9,
        )
    first = explanations[0]
    fig.suptitle(f"{first.image_id} · {first.coverage} · {first.method} · order-two k-SII")
    return fig


_MODE_LINES = {"blur": "-", "mask": ":", "remove": "-."}


def plot_quality(quality: pd.DataFrame) -> Figure:
    """Separate partial-input quality and encoder cost at each visible patch fraction."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    modes = quality["mode"].unique()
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
        for mode in modes:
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
    fig.legend(handles, labels, loc="outside lower center", ncols=len(modes))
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
    """Show aggregate numerical error across seeds, separately for SV and unordered pairs."""
    errors = benchmarks.loc[benchmarks["member_id"] == "aggregate"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, measure, unit in zip(axes, ("epistemic", "probability"), ("nats", "Δp"), strict=True):
        selected = errors[errors["measure"] == measure]
        for index, name, color in (
            ("SV", "Shapley values", "#1e88e5"),
            ("k-SII", "k-SII pairs", "#ff0d57"),
        ):
            grouped = selected.loc[selected["index"] == index].groupby("budget")["rmse"]
            means = grouped.mean()
            ax.plot(
                means.index, means.to_numpy(), marker="o", label=name, color=color, clip_on=False
            )
        ax.set(title=measure.title(), xlabel="Coalition budget", ylabel=f"Mean RMSE [{unit}]")
        ax.set_xticks(sorted(errors["budget"].unique()))
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    fig.suptitle(
        f"{errors.iloc[0]['image_id']} · {errors.iloc[0]['mode']} · {errors['seed'].nunique()} estimator seeds"
    )
    return fig


def export_results(
    topic: Path,
    data: PreparedData,
    config: Config,
    runtime: RuntimeInfo,
    heads: Mapping[Coverage, FittedHeads],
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
        key = f"{item.image_id}_{item.mode}_{item.coverage}_{item.method}"
        fingerprint = heads[item.coverage].fingerprint
        np.savez_compressed(
            output / "games" / f"{key}.npz",
            image_id=item.image_id,
            mode=item.mode,
            method=item.method,
            coverage=item.coverage,
            head_fingerprint=fingerprint,
            mask_ids=coalition_rows(item.table.coalitions),
            coalitions=item.table.coalitions,
            allow_pickle=False,
            **item.analysis.archive(),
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
                    head_fingerprint=fingerprint,
                    coverage=item.coverage,
                    method=item.method,
                    units="delta p" if short == "P" else "nats",
                )
        row: dict[str, object] = {
            "image_id": item.image_id,
            "mode": item.mode,
            "coverage": item.coverage,
            "method": item.method,
            "archive": f"games/{key}.npz",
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
    masks = quality_coalitions(config)
    np.savez_compressed(
        output / "quality_coalitions.npz", mask_ids=coalition_rows(masks), coalitions=masks
    )
    quality.to_csv(output / "quality_metrics.csv", index=False)
    benchmarks.to_csv(output / "approximation_benchmark.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(output / "game_summary.csv", index=False)
    versions = package_versions()
    versions["transformers"] = version("transformers")
    versions["experiment_source"] = source_digest(topic)
    versions["notebook_source"] = notebook_digest(topic)
    versions["encoder_implementation"] = str(
        encoder_identity(config, runtime)["feature_algorithm_sha256"]
    )
    versions["sampler"] = "probly.representer.Sampler, member axis 0"
    report = {
        "config": asdict(config),
        "runtime": asdict(runtime),
        "versions": versions,
        "classes": data["classes"],
        "units": {"P_raw": "probability", "P_attribution": "delta p", "TU_AU_EU": "nats"},
        "training": {
            coverage: {
                "head_fingerprint": fitted.fingerprint,
                "selected_epochs": [head["best_epoch"] for head in fitted.checkpoints],
                "head_cache_reused": fitted.loaded_from_cache,
                "train_ids": [
                    data["identities"]["trainval"][i]
                    for i in training_indices(data, config, coverage).tolist()
                ],
            }
            for coverage, fitted in heads.items()
        },
        "label_hashes": {split: digest(tensor) for split, tensor in data["labels"].items()},
        "feature_fingerprints": dict(feature_fingerprints),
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
