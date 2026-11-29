"""Test whether layer-importance signals agree with a layer-ablation ground truth.

For each parent seed this script:

1. reloads the unpruned parent adapter on a fresh FP32 base model;
2. captures two activation signals per Transformer block on the *training*
   split (adapter output norm and projection input norm) and writes
   ``activation_importance.json`` for ``run_pruning_comparison.py
   --methods activation_gars``;
3. removes each block's LoRA update in turn (scaling set to zero, restored
   afterwards) and records the rise in validation loss: the ablation
   importance used as the reference ranking;
4. correlates the gradient score, both activation scores, the squared
   spectral entropy and flatness of the block's adapter, and depth with that
   reference, raw and after controlling for depth.

The ablation reference uses the validation split, so these correlations are
diagnostics only. No allocation in this project is tuned on them. With 12
blocks per seed, every correlation is descriptive; no significance is claimed.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from gars.data import glue_pair_loader
from gars.diagnostics import (
    descriptive_stats,
    pairwise_profile_correlations,
    partial_spearman_rank_correlation,
    spearman_rank_correlation,
)
from gars.evaluation import evaluate_sequence_classifier
from gars.reliability import (
    ablate_lora_layers,
    capture_lora_activation_scores,
    lora_modules_by_layer,
)
from gars.spectral import (
    normalized_squared_spectral_entropy,
    qr_svd_lora_update,
    squared_spectral_flatness,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SIGNALS = (
    "gradient",
    "activation_lora_output",
    "activation_input",
    "spectral_entropy",
    "spectral_flatness",
    "depth",
)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}.")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _device(name: str) -> torch.device:
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(name)


def _dtype_kwargs() -> dict[str, torch.dtype]:
    major = int(transformers.__version__.split(".", maxsplit=1)[0])
    return {"dtype": torch.float32} if major >= 5 else {"torch_dtype": torch.float32}


def _spectral_profile(model: torch.nn.Module) -> dict[str, dict[int, float]]:
    entropy: dict[int, list[float]] = {}
    flatness: dict[int, list[float]] = {}
    for layer_id, modules in lora_modules_by_layer(model).items():
        for _, module in modules:
            a = module.lora_A["default"].weight.detach().float().cpu()
            b = module.lora_B["default"].weight.detach().float().cpu()
            _, singular_values, _ = qr_svd_lora_update(a, b)
            entropy.setdefault(layer_id, []).append(
                normalized_squared_spectral_entropy(singular_values)
            )
            flatness.setdefault(layer_id, []).append(squared_spectral_flatness(singular_values))
    return {
        "spectral_entropy": {k: float(np.mean(v)) for k, v in entropy.items()},
        "spectral_flatness": {k: float(np.mean(v)) for k, v in flatness.items()},
    }


def _correlations(
    signals: dict[str, dict[int, float]],
    reference: dict[int, float],
) -> dict[str, dict[str, float | None]]:
    layers = sorted(reference)
    ref = [reference[layer] for layer in layers]
    depth = [float(layer) for layer in layers]
    output: dict[str, dict[str, float | None]] = {}
    for name, profile in signals.items():
        values = [profile[layer] for layer in layers]
        output[name] = {
            "spearman_rho": spearman_rank_correlation(values, ref),
            "partial_spearman_rho_controlling_depth": (
                None if name == "depth" else partial_spearman_rank_correlation(values, ref, depth)
            ),
        }
    return output


def analyze_seed(
    config: dict[str, Any],
    seed: int,
    parent_root: Path,
    output_root: Path,
    device: torch.device,
    activation_max_examples: int | None,
    allow_floating_revision: bool,
) -> dict[str, Any]:
    seed_dir = parent_root / f"seed_{seed}"
    adapter_dir = seed_dir / "parent_adapter"
    metadata = _load_json(seed_dir / "run_metadata.json")
    gradient_data = _load_json(seed_dir / "gradient_importance.json")
    if metadata.get("seed") != seed or gradient_data.get("seed") != seed:
        raise RuntimeError(f"Seed mismatch in {seed_dir}.")
    gradient = {
        int(k): float(v) for k, v in gradient_data["importance_by_transformer_block"].items()
    }

    revision = metadata.get("base_model_revision") or config["model"].get("revision", "main")
    if not re.fullmatch(r"[0-9a-f]{40}", str(revision)) and not allow_floating_revision:
        raise RuntimeError(
            f"Unpinned base-model revision {revision!r}; pin it or pass "
            "--allow-floating-revision after verifying the cached snapshot."
        )

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, use_fast=True)
    batch_size = int(config["training"]["per_device_batch_size"])
    validation_loader = glue_pair_loader(config, tokenizer, "validation_split", batch_size)
    train_loader = glue_pair_loader(
        config, tokenizer, "train_split", batch_size, max_examples=activation_max_examples
    )

    base = AutoModelForSequenceClassification.from_pretrained(
        config["model"]["id"],
        revision=revision,
        num_labels=int(config["model"].get("num_labels", 2)),
        **_dtype_kwargs(),
    )
    base.config.problem_type = "single_label_classification"
    model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)
    model.to(device)
    model.eval()

    parent_metrics, _ = evaluate_sequence_classifier(model, validation_loader, device)
    recorded = metadata["final_validation"]
    if abs(float(parent_metrics["accuracy"]) - float(recorded["accuracy"])) > 1e-9:
        print(
            f"WARNING seed {seed}: reloaded parent accuracy {parent_metrics['accuracy']} "
            f"differs from the recorded {recorded['accuracy']}.",
            flush=True,
        )

    activation = capture_lora_activation_scores(model, train_loader, device)
    activation_payload = {
        "seed": seed,
        "capture_split": config["dataset"].get("train_split", "train"),
        "capture_max_examples": activation_max_examples,
        "lora_output_by_layer": {str(k): v for k, v in activation["lora_output_by_layer"].items()},
        "input_by_layer": {str(k): v for k, v in activation["input_by_layer"].items()},
        "per_module": activation["per_module"],
        "definition": (
            "Root of the summed per-module mean squared token L2 norm over non-padding "
            "tokens, in eval mode. lora_output = scaling * B(A(x)); input = x."
        ),
    }
    out_dir = output_root / f"seed_{seed}"
    _write_json(out_dir / "activation_importance.json", activation_payload)

    layers = sorted(lora_modules_by_layer(model))
    if set(layers) != set(gradient):
        raise RuntimeError("Gradient-importance layers differ from adapted layers.")
    ablation: dict[int, dict[str, float]] = {}
    for layer_id in layers:
        with ablate_lora_layers(model, [layer_id]):
            metrics, _ = evaluate_sequence_classifier(model, validation_loader, device)
        ablation[layer_id] = {
            "loss": float(metrics["loss"]),
            "mean_example_loss": float(metrics["mean_example_loss"]),
            "accuracy": float(metrics["accuracy"]),
            "delta_mean_example_loss": float(metrics["mean_example_loss"])
            - float(parent_metrics["mean_example_loss"]),
            "delta_accuracy": float(metrics["accuracy"]) - float(parent_metrics["accuracy"]),
        }
        print(
            f"seed {seed} layer {layer_id}: ablation loss rise "
            f"{ablation[layer_id]['delta_mean_example_loss']:+.5f}, "
            f"accuracy change {ablation[layer_id]['delta_accuracy']:+.4f}",
            flush=True,
        )

    reference = {layer: ablation[layer]["delta_mean_example_loss"] for layer in layers}
    spectral = _spectral_profile(model)
    signals = {
        "gradient": gradient,
        "activation_lora_output": activation["lora_output_by_layer"],
        "activation_input": activation["input_by_layer"],
        "spectral_entropy": spectral["spectral_entropy"],
        "spectral_flatness": spectral["spectral_flatness"],
        "depth": {layer: float(layer) for layer in layers},
    }
    result = {
        "seed": seed,
        "parent_validation_reloaded": parent_metrics,
        "reference": "validation mean per-example loss rise when the block's LoRA is removed",
        "ablation_by_layer": {str(k): v for k, v in ablation.items()},
        "signals_by_layer": {
            name: {str(k): float(v) for k, v in profile.items()}
            for name, profile in signals.items()
        },
        "correlation_with_ablation_importance": _correlations(signals, reference),
    }
    _write_json(out_dir / "signal_reliability.json", result)

    del model, base
    if device.type == "mps":
        torch.mps.empty_cache()
    return result


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "seeds": [r["seed"] for r in results],
        "layers_per_seed": len(results[0]["ablation_by_layer"]),
        "signals": {},
    }
    for signal in SIGNALS:
        raw = [
            r["correlation_with_ablation_importance"][signal]["spearman_rho"] for r in results
        ]
        partial = [
            r["correlation_with_ablation_importance"][signal][
                "partial_spearman_rho_controlling_depth"
            ]
            for r in results
        ]
        summary["signals"][signal] = {
            "spearman_rho_by_seed": raw,
            "spearman_rho": descriptive_stats([x for x in raw if x is not None]),
            "partial_rho_by_seed": partial,
            "partial_rho_controlling_depth": descriptive_stats(
                [x for x in partial if x is not None]
            ),
        }
    profiles = {
        f"seed_{r['seed']}": {
            layer: entry["delta_mean_example_loss"]
            for layer, entry in r["ablation_by_layer"].items()
        }
        for r in results
    }
    pairs = pairwise_profile_correlations(profiles) if len(profiles) > 1 else []
    summary["ablation_importance_cross_seed"] = {
        "pairs": pairs,
        "spearman_rho": descriptive_stats(
            [p["spearman_rho"] for p in pairs if p["spearman_rho"] is not None]
        ),
    }
    return summary


def _fmt(stats: dict[str, Any]) -> str:
    if not stats or stats.get("mean") is None:
        return "n/a"
    sd = stats.get("sample_std")
    return f"{stats['mean']:+.3f}" + (f" ± {sd:.3f}" if sd is not None else "")


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# Signal reliability against layer-ablation importance",
        "",
        "Spearman correlation between each layer score and the validation-loss rise when",
        (
            "that layer's LoRA update is removed (mean ± sample SD over seeds "
            f"{', '.join(str(s) for s in summary['seeds'])})."
        ),
        "",
        "| Signal | Spearman rho | Partial rho, depth controlled |",
        "| --- | ---: | ---: |",
    ]
    for signal, entry in summary["signals"].items():
        lines.append(
            f"| {signal} | {_fmt(entry['spearman_rho'])} | "
            f"{_fmt(entry['partial_rho_controlling_depth'])} |"
        )
    cross = summary["ablation_importance_cross_seed"]["spearman_rho"]
    lines += [
        "",
        f"Cross-seed agreement of the ablation profile: mean pairwise rho {_fmt(cross)}.",
        "",
        (
            f"Descriptive only: {summary['layers_per_seed']} layers per seed, "
            "validation-split reference, no significance claim."
        ),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "v1_deberta_rte.json"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument(
        "--parent-root", type=Path, default=PROJECT_ROOT / "results" / "v1_parent_rte"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "results" / "v2_signal_reliability" / "rte",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--activation-max-examples",
        type=int,
        default=None,
        help="Cap the training examples used for activation capture (default: all).",
    )
    parser.add_argument("--allow-floating-revision", action="store_true")
    args = parser.parse_args()

    config = _load_json(args.config)
    seeds = args.seeds or [int(s) for s in config["seeds"]]
    device = _device(args.device)
    results = [
        analyze_seed(
            config,
            seed,
            args.parent_root,
            args.output_root,
            device,
            args.activation_max_examples,
            args.allow_floating_revision,
        )
        for seed in seeds
    ]
    summary = summarize(results)
    _write_json(args.output_root / "summary.json", summary)
    write_markdown(summary, args.output_root / "summary.md")
    print((args.output_root / "summary.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
