"""Run the matched-budget pruning comparison over several parameter budgets.

Each (fraction, seed) cell calls ``run_pruning_comparison.py`` once, with the
same tau bounds for every fraction so that the policy definitions do not change
across the curve. Outputs go to ``<output-root>/frac_<f>/seed_<s>/``.

Run ``--dry-run`` first: it prints every realized budget without loading a
model, and fails fast if a policy cannot reach a target under the chosen
bounds. The default lower bound (0.30) is wider than V1's 0.80 because a
uniform energy threshold of 0.80 cannot reach budgets far below 60%.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMPARISON_SCRIPT = PROJECT_ROOT / "scripts" / "run_pruning_comparison.py"
DEFAULT_METHODS = [
    "uniform_local_energy",
    "global_singular_value",
    "gars",
    "depth_monotone_gars",
    "activation_gars",
]


def fraction_label(fraction: float) -> str:
    """Stable directory label, e.g. 0.25 -> 'frac_0p25'."""
    return "frac_" + f"{fraction:.2f}".replace(".", "p")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "v1_deberta_rte.json"
    )
    parser.add_argument(
        "--fractions", type=float, nargs="+", default=[0.60, 0.40, 0.25, 0.15, 0.10]
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    parser.add_argument("--tau-min", type=float, default=0.30)
    parser.add_argument("--tau-max", type=float, default=None)
    parser.add_argument(
        "--parent-root", type=Path, default=PROJECT_ROOT / "results" / "v1_parent_rte"
    )
    parser.add_argument(
        "--reliability-root",
        type=Path,
        default=PROJECT_ROOT / "results" / "v2_signal_reliability" / "rte",
        help="Where analyze_signal_reliability.py wrote activation_importance.json.",
    )
    parser.add_argument(
        "--output-root", type=Path, default=PROJECT_ROOT / "results" / "v2_budget_sweep" / "rte"
    )
    parser.add_argument("--activation-signal", choices=["lora_output", "input"],
                        default="lora_output")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip cells that already have a comparison_summary.json.")
    parser.add_argument("--allow-floating-revision", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    seeds = args.seeds or [int(s) for s in config["seeds"]]
    for fraction in args.fractions:
        if not 0.0 < fraction < 1.0:
            raise ValueError(f"Invalid fraction {fraction}.")

    if "activation_gars" in args.methods:
        missing = [
            seed for seed in seeds
            if not (args.reliability_root / f"seed_{seed}" / "activation_importance.json").is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"No activation_importance.json for seeds {missing} under "
                f"{args.reliability_root}. Run scripts/analyze_signal_reliability.py first, "
                "or drop activation_gars from --methods."
            )

    manifest = {
        "config": str(args.config),
        "fractions": args.fractions,
        "seeds": seeds,
        "methods": args.methods,
        "tau_min": args.tau_min,
        "tau_max": args.tau_max,
        "activation_signal": args.activation_signal,
        "parent_root": str(args.parent_root),
    }
    if not args.dry_run:
        args.output_root.mkdir(parents=True, exist_ok=True)
        (args.output_root / "sweep_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

    for fraction in args.fractions:
        for seed in seeds:
            cell_root = args.output_root / fraction_label(fraction)
            if args.skip_existing and (cell_root / f"seed_{seed}" / "comparison_summary.json").is_file():
                print(f"Skipping existing {cell_root}/seed_{seed}", flush=True)
                continue
            command = [
                sys.executable,
                str(COMPARISON_SCRIPT),
                "--config", str(args.config),
                "--seed", str(seed),
                "--parent-root", str(args.parent_root),
                "--output-root", str(cell_root),
                "--device", args.device,
                "--target-fraction", str(fraction),
                "--tau-min", str(args.tau_min),
                "--methods", *args.methods,
                "--evaluate-parent",
            ]
            if args.tau_max is not None:
                command += ["--tau-max", str(args.tau_max)]
            if "activation_gars" in args.methods:
                command += [
                    "--activation-importance",
                    str(args.reliability_root / f"seed_{seed}" / "activation_importance.json"),
                    "--activation-signal", args.activation_signal,
                ]
            if args.dry_run:
                command.append("--dry-run")
            if args.allow_floating_revision:
                command.append("--allow-floating-revision")
            if args.skip_existing:
                command.append("--overwrite")
            print(f"\n=== fraction {fraction:.2f}, seed {seed} ===", flush=True)
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
