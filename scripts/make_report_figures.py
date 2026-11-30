"""Draw the V1 figures used in the Phase 1 report.

The numbers are copied from the committed result write-ups so the figures can be
rebuilt without the local run artefacts:
  docs/v1_seeded_results.md            (beta sweep)
  docs/v1_latency_benchmark_results.md (latency)
  docs/gars_gradient_alignment_ablation.md (cyclic shifts)

Outputs vector PDFs (and PNG previews) in report/figures/, where the report reads them.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

BETA = [0.0, 0.25, 0.5, 0.75, 1.0]
RANK_RHO = [0.93196370, 0.86575494, 0.82880516, 0.78547120, 0.75841963]
RANK_RHO_SD = [0.01267539, 0.07284363, 0.10896428, 0.12447326, 0.14920505]
LOSS_VS_PARENT = [0.00400734, 0.00095632, 0.00100286, 0.00099110, 0.00092482]
LOSS_VS_PARENT_SD = [0.00379167, 0.00099421, 0.00100317, 0.00103638, 0.00094576]

LATENCY = {
    "Unmerged": {
        "GARS": [1.0258, 1.1211, 1.0361],
        "Uniform local energy": [1.0263, 1.0886, 0.9378],
        "Global singular value": [1.0248, 1.0000, 0.9803],
    },
    "Merged": {
        "GARS": [1.0103, 1.0166, 0.9190],
        "Uniform local energy": [0.9736, 0.9256, 0.8849],
        "Global singular value": [0.9872, 0.9513, 0.8734],
    },
}
COLOURS = {"GARS": "#1f5fa8", "Uniform local energy": "#e07a1f",
           "Global singular value": "#8a5a9e"}

CYCLIC = {
    42: [-0.000311744, -0.000259467, 0.000908435, 0.002606852, -0.002065677,
         -0.003579878, 0.002763649, -0.016534590, 0.003607569, -0.013692583, 0.001244752],
    123: [-0.000099618, -0.000613826, 0.000589147, 0.000607172, 0.001972659,
          -0.001281383, 0.000489337, -0.008428396, 0.000468111, 0.000717154, 0.000394889],
    999: [-0.000144301, 0.000526606, 0.000239546, 0.001130449, 0.002629342,
          0.000618619, 0.015882478, 0.000218740, 0.007392589, 0.010396453, 0.000073215],
}


def _save(fig, out_dir: Path, name: str) -> None:
    for suffix in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def beta_figure(out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax = axes[0]
    ax.errorbar(BETA, RANK_RHO, yerr=RANK_RHO_SD, marker="o", color="#1f5fa8",
                capsize=3, linewidth=1.3)
    ax.set_xlabel(r"Gradient exponent $\beta$")
    ax.set_ylabel("Cross-seed rank agreement (Spearman)")
    ax.set_xticks(BETA)
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Allocations get less repeatable as $\\beta$ grows")
    ax = axes[1]
    ax.errorbar(BETA, np.array(LOSS_VS_PARENT) * 1e3, yerr=np.array(LOSS_VS_PARENT_SD) * 1e3,
                marker="s", color="#e07a1f", capsize=3, linewidth=1.3)
    ax.axhline(0, color="0.5", linewidth=0.8, linestyle="--")
    ax.set_xlabel(r"Gradient exponent $\beta$")
    ax.set_ylabel(r"Loss rise over parent ($\times10^{-3}$)")
    ax.set_xticks(BETA)
    ax.set_title("Any $\\beta>0$ gives the same loss")
    fig.tight_layout()
    _save(fig, out_dir, "v1_beta_sweep")


def latency_figure(out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    batches = [1, 8, 32]
    width = 0.26
    for ax, (mode, rows) in zip(axes, LATENCY.items(), strict=True):
        x = np.arange(len(batches))
        for i, (name, values) in enumerate(rows.items()):
            ax.bar(x + (i - 1) * width, values, width, label=name, color=COLOURS[name])
        ax.axhline(1.0, color="0.3", linewidth=0.9, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels([f"batch {b}" for b in batches])
        ax.set_ylim(0.8, 1.15)
        ax.set_title(f"{mode} adapter")
    axes[0].set_ylabel("Mean paired speed-up over parent")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, out_dir, "v1_latency")


def cyclic_figure(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    shifts = np.arange(1, 12)
    for seed, marker, colour in ((42, "o", "#1f5fa8"), (123, "s", "#2a9d8f"),
                                 (999, "^", "#e07a1f")):
        ax.plot(shifts, np.array(CYCLIC[seed]) * 1e3, marker=marker, color=colour,
                linewidth=1.0, markersize=4.5, label=f"Seed {seed}")
    ax.axhline(0, color="0.3", linewidth=0.9, linestyle="--")
    ax.set_xticks(shifts)
    ax.set_xlabel("Cyclic shift of gradient scores across blocks")
    ax.set_ylabel(r"Loss minus observed GARS ($\times10^{-3}$)")
    ax.set_title("Moving the gradient scores to the wrong blocks helps as often as it hurts")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    _save(fig, out_dir, "v1_cyclic_shift")


EDA = {  # results/eda/eda_summary.md
    ("RTE", "train"): (50.2, 53, 151, 286),
    ("RTE", "validation"): (52.7, 51, 152, 243),
    ("MRPC", "train"): (67.4, 51, 71, 102),
    ("MRPC", "validation"): (68.4, 52, 70, 81),
}


def eda_figure(out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    labels = [f"{task}\n{split}" for task, split in EDA]
    x = np.arange(len(labels))
    positive = np.array([v[0] for v in EDA.values()])
    ax = axes[0]
    ax.bar(x, positive, color="#1f5fa8", label="Positive class")
    ax.bar(x, 100 - positive, bottom=positive, color="#e07a1f", label="Negative class")
    ax.axhline(50, color="0.2", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Share of examples (%)")
    ax.set_title("MRPC is two-thirds positive")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.5)
    ax = axes[1]
    for i, (median, p95, longest) in enumerate(v[1:] for v in EDA.values()):
        ax.plot([i, i], [median, longest], color="0.6", linewidth=1.2, zorder=1)
        ax.scatter([i], [median], color="#1f5fa8", zorder=3, label="Median" if i == 0 else None)
        ax.scatter([i], [p95], color="#2a9d8f", marker="s", zorder=3,
                   label="95th percentile" if i == 0 else None)
        ax.scatter([i], [longest], color="#e07a1f", marker="^", zorder=3,
                   label="Longest" if i == 0 else None)
    ax.axhline(256, color="#b23a48", linewidth=1.0, linestyle="--", label="Truncation (256)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Tokens per sentence pair")
    ax.set_ylim(0, 310)
    ax.set_title("Almost nothing is truncated")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.tight_layout()
    _save(fig, out_dir, "eda_overview")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "report" / "figures")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    beta_figure(args.out_dir)
    latency_figure(args.out_dir)
    cyclic_figure(args.out_dir)
    eda_figure(args.out_dir)
    print(f"Wrote figures to {args.out_dir}")


if __name__ == "__main__":
    main()
