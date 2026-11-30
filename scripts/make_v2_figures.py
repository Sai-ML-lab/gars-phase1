"""Draw the Phase 1 V2 report figures from the committed summary CSVs.

Inputs (both small, committed):
  results/v2_budget_sweep/rte/analysis/budget_sweep_aggregate.csv
  results/v2_signal_reliability/rte/per_layer_signals.csv

Outputs vector PDFs (and PNG previews) in report/figures/, where the report reads them.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

POLICIES = [
    ("gars", "GARS", "#1f5fa8", "o"),
    ("depth_monotone_gars", "Depth-only control", "#7fa7d6", "s"),
    ("activation_gars", "Activation-guided", "#2a9d8f", "^"),
    ("uniform_local_energy", "Uniform local energy", "#e07a1f", "D"),
    ("global_singular_value", "Global singular value", "#8a5a9e", "v"),
]

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def budget_curve(aggregate: pd.DataFrame, out_dir: Path) -> None:
    fractions = sorted(aggregate["fraction"].unique(), reverse=True)
    parent = aggregate[aggregate["method"] == "parent"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    offsets = np.linspace(-0.012, 0.012, len(POLICIES))
    for (metric, scale, label), ax in zip(
        [("accuracy", 100.0, "Validation accuracy (%)"), ("loss", 1.0, "Validation loss")],
        axes,
        strict=True,
    ):
        p_mean = parent[f"{metric}_mean"] * scale
        p_sd = parent[f"{metric}_sd"] * scale
        ax.axhspan(p_mean - p_sd, p_mean + p_sd, color="0.88", zorder=0)
        ax.axhline(p_mean, color="0.45", linestyle="--", linewidth=1, zorder=1,
                   label="Unpruned parent (± SD)")
        for (key, name, colour, marker), offset in zip(POLICIES, offsets, strict=True):
            rows = aggregate[aggregate["method"] == key].set_index("fraction").loc[fractions]
            x = np.array(fractions) * 100 + offset * 100
            ax.errorbar(x, rows[f"{metric}_mean"] * scale, yerr=rows[f"{metric}_sd"] * scale,
                        color=colour, marker=marker, markersize=4, linewidth=1.2,
                        capsize=2, elinewidth=0.8, label=name, zorder=3)
        small = aggregate[aggregate["method"].str.startswith("small_lora")]
        ax.errorbar(small["fraction"] * 100, small[f"{metric}_mean"] * scale,
                    yerr=small[f"{metric}_sd"] * scale, color="black", marker="X",
                    markersize=6, linestyle="none", capsize=2, elinewidth=0.8,
                    label="Small LoRA trained from scratch", zorder=4)
        ax.set_xlabel("LoRA A/B parameters kept (% of rank-32 parent)")
        ax.set_ylabel(label)
        ax.set_xlim(65, 5)
        ax.set_xticks([60, 40, 25, 15, 10])
    axes[0].set_title("Accuracy is flat down to 10% for every policy")
    axes[1].set_title("Loss rises slightly; no policy dominates")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for suffix in ("pdf", "png"):
        fig.savefig(out_dir / f"v2_budget_curve.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def layer_profiles(signals: pd.DataFrame, out_dir: Path) -> None:
    layers = sorted(signals["layer"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))

    ax = axes[0]
    mean = signals.groupby("layer")["ablation_dloss"].mean().loc[layers]
    ax.bar(layers, mean, color="#1f5fa8", alpha=0.75, label="Mean over seeds")
    for seed, marker in zip(sorted(signals["seed"].unique()), ("o", "s", "^"), strict=True):
        rows = signals[signals["seed"] == seed].set_index("layer").loc[layers]
        ax.scatter(layers, rows["ablation_dloss"], s=12, color="black", marker=marker,
                   zorder=3, label=f"Seed {seed}")
    ax.axhline(0, color="0.3", linewidth=0.8)
    ax.set_yscale("symlog", linthresh=0.02)
    ax.set_xticks(layers)
    ax.set_xlabel("Transformer block")
    ax.set_ylabel("Validation loss rise when removed")
    ax.set_title("Only the last block matters when removed")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")

    ax = axes[1]
    for column, name, colour in (
        ("gradient", "Gradient norm", "#1f5fa8"),
        ("act_out", "Adapter output norm", "#2a9d8f"),
        ("entropy", "Spectral entropy", "#e07a1f"),
    ):
        per_seed = signals.pivot(index="layer", columns="seed", values=column).loc[layers]
        scaled = per_seed / per_seed.max()
        ax.plot(layers, scaled.mean(axis=1), color=colour, marker="o", markersize=3.5,
                label=name)
        ax.fill_between(layers, scaled.min(axis=1), scaled.max(axis=1), color=colour,
                        alpha=0.15, linewidth=0)
    ax.set_xticks(layers)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Transformer block")
    ax.set_ylabel("Signal / per-seed maximum")
    ax.set_title("Signals mostly track depth")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(out_dir / f"v2_layer_profiles.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", type=Path, default=PROJECT_ROOT / "results" /
                        "v2_budget_sweep" / "rte" / "analysis" / "budget_sweep_aggregate.csv")
    parser.add_argument("--signals", type=Path, default=PROJECT_ROOT / "results" /
                        "v2_signal_reliability" / "rte" / "per_layer_signals.csv")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "report" / "figures")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    budget_curve(pd.read_csv(args.aggregate), args.out_dir)
    layer_profiles(pd.read_csv(args.signals), args.out_dir)
    print(f"Wrote figures to {args.out_dir}")


if __name__ == "__main__":
    main()
