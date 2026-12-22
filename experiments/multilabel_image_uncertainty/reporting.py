"""Plot and export complete scalar-game comparisons for the multi-label pilot."""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from textwrap import fill
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiments._shared.regions import coalition_rows, exact_plot_values
from experiments._shared.runtime import digest, notebook_digest, package_versions, source_digest
from matplotlib.ticker import MaxNLocator

from shapiq.plot import interaction_heatmap_plot, region_attribution_plot
from shapiq_games.vision import ViTRegionEncoder

from .model import MEASURES, METHODS, output_name

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from experiments._shared.runtime import RuntimeInfo
    from matplotlib.figure import Figure

    from .model import Config, Explanation, FittedHeads, Method


_MEASURE_TITLES = {
    "probability": "Probability",
    "total": "Total uncertainty",
    "aleatoric": "Aleatoric uncertainty",
    "epistemic": "Epistemic uncertainty",
}
_METHOD_TITLES = {"ensemble": "Ensemble", "mc_dropout": "MC Dropout"}


def _select(
    explanations: Sequence[Explanation],
    method: Method,
    target_id: int,
) -> list[Explanation]:
    selected = [
        item for item in explanations if item.method == method and target_id in item.target_ids
    ]
    if not selected or len({item.image_id for item in selected}) != 1:
        msg = "Select one image and an explained label."
        raise ValueError(msg)
    return selected


def plot_explanations(
    explanations: Sequence[Explanation],
    label_names: Sequence[str],
    *,
    method: Method,
    target_id: int,
    overlay_image: bool = False,
    show_region_ids: bool = False,
) -> Figure:
    """Compare exact regional contributions with an optional image overlay and labels."""
    selected = _select(explanations, method, target_id)
    paired = [
        item
        for item in explanations
        if item.image_id == selected[0].image_id and target_id in item.target_ids
    ]
    fig, axes = plt.subplots(
        len(selected),
        len(MEASURES) + 1,
        figsize=(15.5, 2.85 * len(selected) + 1),
        squeeze=False,
        layout="constrained",
    )
    fig.suptitle(
        fill(
            f"{selected[0].image_id} · {label_names[target_id]} · {_METHOD_TITLES[method]}",
            width=75,
        )
    )
    limits = {}
    for measure in MEASURES:
        key = output_name(target_id, measure)
        participating = [item.exact[key]["SV"].get_n_order_values(1) for item in paired]
        limits[measure] = max(1e-12, *(float(np.max(np.abs(values))) for values in participating))
    entropy_limit = max(limits[measure] for measure in MEASURES if measure != "probability")
    for row, item in enumerate(selected):
        regions = item.bound.regions
        region_attribution_plot(
            exact_plot_values(item.exact[output_name(target_id, "probability")]["SV"], 1),
            regions,
            image=item.bound.image,
            show_region_ids=True,
            overlay_alpha=0.0,
            ax=axes[row, 0],
            colorbar=False,
        )
        axes[row, 0].set_title(f"{item.mode.title()} · region IDs")
        for column, measure in enumerate(MEASURES, start=1):
            key = output_name(target_id, measure)
            probability = measure == "probability"
            region_attribution_plot(
                exact_plot_values(item.exact[key]["SV"], 1),
                regions,
                image=item.bound.image if overlay_image else None,
                show_region_ids=show_region_ids,
                ax=axes[row, column],
                max_score=limits[measure] if probability else entropy_limit,
                colorbar=False,
            )
            values = item.scores[key]
            axes[row, column].set_title(
                f"{_MEASURE_TITLES[measure]}\nEmpty {values[0]:.4g} · full {values[-1]:.4g}",
                fontsize=10,
            )
    fig.colorbar(
        axes[0, 1].images[0],
        ax=axes[:, 1].tolist(),
        label="Shapley contribution (Δp)",
        location="bottom",
        shrink=0.85,
        ticks=MaxNLocator(nbins=4),
    )
    fig.colorbar(
        axes[0, 2].images[0],
        ax=axes[:, 2:].ravel().tolist(),
        label="Shapley contribution (nats)",
        location="bottom",
        shrink=0.65,
        ticks=MaxNLocator(nbins=7),
    )
    return fig


def plot_interactions(
    explanations: Sequence[Explanation],
    label_names: Sequence[str],
    *,
    method: Method,
    target_id: int,
) -> Figure:
    """Show exact order-two contributions for AU and EU with a shared signed scale."""
    selected = _select(explanations, method, target_id)
    paired = [
        item
        for item in explanations
        if item.image_id == selected[0].image_id and target_id in item.target_ids
    ]
    keys = [output_name(target_id, measure) for measure in ("aleatoric", "epistemic")]
    limit = max(
        1e-12,
        *(
            float(np.max(np.abs(item.exact[key]["k-SII"].get_n_order_values(2))))
            for item in paired
            for key in keys
        ),
    )
    measures = ("aleatoric", "epistemic")
    panel_names = [[f"{measure}-{item.mode}" for item in selected] for measure in measures]
    fig, axes = plt.subplot_mosaic(
        [["reference", *row] for row in panel_names],
        figsize=(3.7 * (len(selected) + 1), 7.3),
        layout="constrained",
    )
    fig.suptitle(
        fill(f"{label_names[target_id]} · {_METHOD_TITLES[method]} · order-two k-SII", width=75)
    )
    reference = selected[0]
    region_attribution_plot(
        exact_plot_values(reference.exact[keys[0]]["SV"], 1),
        reference.bound.regions,
        image=reference.bound.image,
        show_region_ids=True,
        overlay_alpha=0.0,
        ax=axes["reference"],
        colorbar=False,
    )
    axes["reference"].set_title("Region IDs")
    for panels, key, measure in zip(panel_names, keys, measures, strict=True):
        for panel, item in zip(panels, selected, strict=True):
            ax = axes[panel]
            interaction_heatmap_plot(
                exact_plot_values(item.exact[key]["k-SII"], 2),
                ax=ax,
                max_score=limit,
                colorbar=False,
            )
            ax.set_title(f"{item.mode.title()} · {_MEASURE_TITLES[measure]}")
    pair_axes = [axes[panel] for row in panel_names for panel in row]
    fig.colorbar(
        pair_axes[0].images[0],
        ax=pair_axes,
        label="Pair interaction (nats)",
        shrink=0.85,
        ticks=MaxNLocator(nbins=7),
    )
    return fig


def plot_prediction_members(
    explanations: Sequence[Explanation],
    label_names: Sequence[str],
    *,
    mode: str | None = None,
) -> Figure:
    """Compare member probabilities at the full image and the strategy's empty coalition."""
    if mode is None and explanations:
        mode = explanations[0].mode
    if mode is None:
        msg = "Choose at least one explained image."
        raise ValueError(msg)
    selected = [item for item in explanations if item.mode == mode]
    if (
        len(selected) != len(METHODS)
        or {item.method for item in selected} != set(METHODS)
        or len({item.image_id for item in selected}) != 1
    ):
        msg = "Select one image with both uncertainty methods in the requested mode."
        raise ValueError(msg)
    fig, axes = plt.subplots(
        len(selected[0].target_ids),
        len(selected),
        figsize=(11, 3 * len(selected[0].target_ids)),
        squeeze=False,
        sharey=True,
        layout="constrained",
    )
    fig.suptitle(
        f"{mode.title()} · Member probabilities for the empty coalition and the full image"
    )
    for column, item in enumerate(selected):
        for row, target in enumerate(item.target_ids):
            ax = axes[row, column]
            sample_numbers = np.arange(1, item.member_probabilities.shape[0] + 1)
            for coalition, name in ((0, "Empty"), (-1, "Full")):
                ax.scatter(
                    sample_numbers,
                    item.member_probabilities[:, coalition, target],
                    s=18,
                    label=name,
                )
            ax.set(
                title=fill(f"{label_names[target]} · {_METHOD_TITLES[item.method]}", width=45),
                xlabel="Ensemble member" if item.method == "ensemble" else "Dropout draw",
                ylabel="Presence probability",
                ylim=(-0.03, 1.03),
            )
            count = len(sample_numbers)
            ax.set_xticks(np.linspace(1, count, min(count, 7)).round().astype(int))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    return fig


def export_results(
    topic: Path,
    explanations: Sequence[Explanation],
    benchmarks: pd.DataFrame,
    config: Config,
    runtime: RuntimeInfo,
    heads: FittedHeads,
    label_names: Sequence[str],
    *,
    training_manifest_sha256: str,
    true_targets: Mapping[str, Sequence[int]] | None = None,
    own_image: bool = False,
) -> pd.DataFrame:
    """Persist independent game arrays, native InteractionValues, and runtime provenance."""
    root = topic / "outputs"
    if own_image:
        root /= "own_image"
    game_dir = root / "games"
    interaction_dir = root / "interactions"
    game_dir.mkdir(parents=True, exist_ok=True)
    interaction_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in explanations:
        image_key = hashlib.sha256(item.image_id.encode()).hexdigest()[:14]
        key = f"{image_key}_{item.mode}_{item.method}"
        observed = (
            [-1] * heads.n_labels if true_targets is None else list(true_targets[item.image_id])
        )
        np.savez_compressed(
            game_dir / f"{key}.npz",
            source_image_id=np.asarray(item.image_id),
            mode=np.asarray(item.mode),
            method=np.asarray(item.method),
            image=item.bound.image,
            regions=item.bound.regions,
            coalitions=item.table.coalitions,
            mask_ids=coalition_rows(item.table.coalitions),
            head_fingerprint=heads.fingerprint,
            allow_pickle=False,
            **{
                name: array
                for target, analysis in item.analyses.items()
                for name, array in analysis.archive(f"label_{target}_").items()
            },
            label_names=np.asarray(label_names),
            true_targets=np.asarray(observed),
            target_ids=np.asarray(item.target_ids),
            member_probabilities=item.member_probabilities,
            score_names=np.asarray(list(item.scores)),
            scores=np.stack(list(item.scores.values())),
        )
        for target in item.target_ids:
            row: dict[str, object] = {
                "image_id": item.image_id,
                "mask": item.mode,
                "archive": f"games/{key}.npz",
                "method": item.method,
                "target_id": target,
                "label": label_names[target],
                "truth": observed[target],
                "encoder_s_original": item.table.encoder_s,
                "feature_cache_lookup_s": item.table.lookup_s,
                "features_from_cache": item.table.loaded_from_cache,
                "head_s": item.head_s,
                "quantification_s": item.quantification_s,
            }
            for measure in MEASURES:
                name = output_name(target, measure)
                units = "probability" if measure == "probability" else "nats"
                row[f"{measure}_units"] = units
                row[f"{measure}_empty"] = float(item.scores[name][0])
                row[f"{measure}_full"] = float(item.scores[name][-1])
                for index, values in item.exact[name].items():
                    values.to_json_file(
                        interaction_dir / f"{key}_label{target}_{measure}_{index}.json",
                        image_id=item.image_id,
                        mode=item.mode,
                        method=item.method,
                        target_id=target,
                        label=label_names[target],
                        truth=observed[target],
                        measure=measure,
                        units=units,
                        head_fingerprint=heads.fingerprint,
                        model_revision=config.model_revision,
                    )
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(root / "game_summary.csv", index=False)
    if not benchmarks.empty:
        benchmarks.to_csv(root / "approximation_benchmark.csv", index=False)
    versions = package_versions()
    versions["experiment_source"] = source_digest(topic)
    versions["notebook_source"] = notebook_digest(topic)
    versions["encoder_implementation"] = digest(
        Path(inspect.getfile(ViTRegionEncoder)).read_text(encoding="utf-8")
    )
    versions["sampler"] = "probly.representer.Sampler, member axis 0"
    versions["transformers"] = version("transformers")
    report = {
        "config": asdict(config),
        "runtime": asdict(runtime),
        "versions": versions,
        "training_manifest_sha256": training_manifest_sha256,
        "head_fingerprint": heads.fingerprint,
        "head_cache_reused": heads.loaded_from_cache,
        "selected_epochs": [item["best_epoch"] for item in heads.checkpoints],
        "train_ids": heads.train_ids,
        "validation_ids": heads.validation_ids,
        "label_names": list(label_names),
        "games": rows,
        "timing": "ViT time excludes preprocessing in bind. Approximation uses cached scalar games.",
    }
    (root / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary
