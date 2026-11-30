"""Exploratory data analysis for the GLUE sentence-pair tasks used in Phase 1.

For each task (default RTE and MRPC) and split it records:

* split sizes and label balance;
* words per sentence and per pair (whitespace tokens);
* model-tokenizer pair length (with special tokens, before truncation) and the
  fraction of pairs that the configured max_length truncates;
* word-set Jaccard overlap between the two sentences, by label;
* exact duplicate pairs shared between train and validation (leakage check).

Outputs ``<output-dir>/eda_summary.json`` and ``.md``, plus vector PDF figures
in ``<figure-dir>``. GLUE test labels are hidden, so only train and validation
are analysed.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABEL_NAMES = {
    "rte": {0: "entailment", 1: "not_entailment"},
    "mrpc": {0: "not_equivalent", 1: "equivalent"},
}
_WORD = re.compile(r"\w+", flags=re.UNICODE)


def _words(text: str) -> list[str]:
    return text.split()


def _jaccard(left: str, right: str) -> float:
    a = {w.lower() for w in _WORD.findall(left)}
    b = {w.lower() for w in _WORD.findall(right)}
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _describe(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "min": float(array.min()),
        "p50": float(np.percentile(array, 50)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": float(array.max()),
    }


def analyze_task(
    task: str,
    dataset_name: str,
    tokenizer: Any,
    max_length: int,
) -> tuple[dict[str, Any], dict[str, dict[str, list[float]]]]:
    raw = load_dataset(dataset_name, task)
    names = LABEL_NAMES.get(task, {})
    summary: dict[str, Any] = {"task": task, "max_length": max_length, "splits": {}}
    series: dict[str, dict[str, list[float]]] = {}
    pair_keys: dict[str, set[tuple[str, str]]] = {}
    for split in ("train", "validation"):
        data = raw[split]
        s1 = list(data["sentence1"])
        s2 = list(data["sentence2"])
        labels = [int(y) for y in data["label"]]
        encoded = tokenizer(s1, s2, truncation=False, add_special_tokens=True)
        token_lengths = [len(ids) for ids in encoded["input_ids"]]
        words1 = [len(_words(t)) for t in s1]
        words2 = [len(_words(t)) for t in s2]
        overlap = [_jaccard(a, b) for a, b in zip(s1, s2, strict=True)]
        counts = {int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True), strict=True)}
        overlap_by_label = {
            names.get(label, str(label)): _describe(
                [o for o, y in zip(overlap, labels, strict=True) if y == label]
            )
            for label in sorted(counts)
        }
        summary["splits"][split] = {
            "examples": len(data),
            "label_counts": {names.get(k, str(k)): v for k, v in counts.items()},
            "label_proportions": {
                names.get(k, str(k)): v / len(data) for k, v in counts.items()
            },
            "sentence1_words": _describe(words1),
            "sentence2_words": _describe(words2),
            "pair_tokens": _describe(token_lengths),
            "truncated_at_max_length": int(sum(n > max_length for n in token_lengths)),
            "truncated_fraction": float(np.mean([n > max_length for n in token_lengths])),
            "word_jaccard_overlap_by_label": overlap_by_label,
        }
        series[split] = {
            "pair_tokens": [float(x) for x in token_lengths],
            "overlap": overlap,
            "labels": [float(y) for y in labels],
        }
        pair_keys[split] = set(zip(s1, s2, strict=True))
    summary["train_validation_exact_duplicate_pairs"] = len(
        pair_keys["train"] & pair_keys["validation"]
    )
    return summary, series


def plot_task(task: str, series: dict[str, dict[str, list[float]]], max_length: int,
              figure_dir: Path) -> list[str]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11})
    paths = []

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for split, colour in (("train", "#4C72B0"), ("validation", "#DD8452")):
        ax.hist(series[split]["pair_tokens"], bins=40, alpha=0.6, density=True,
                label=split, color=colour)
    ax.axvline(max_length, color="black", linestyle="--", linewidth=1.2,
               label=f"max_length = {max_length}")
    ax.set_xlabel("Tokens per sentence pair (with special tokens)")
    ax.set_ylabel("Density")
    ax.set_title(f"{task.upper()}: tokenized pair length")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = figure_dir / f"eda_{task}_token_lengths.pdf"
    fig.savefig(path)
    plt.close(fig)
    paths.append(str(path))

    names = LABEL_NAMES.get(task, {})
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    train = series["train"]
    groups = sorted({int(y) for y in train["labels"]})
    data = [[o for o, y in zip(train["overlap"], train["labels"], strict=True) if int(y) == g]
            for g in groups]
    ax.boxplot(data, tick_labels=[names.get(g, str(g)) for g in groups], showfliers=False)
    ax.set_ylabel("Word-set Jaccard overlap")
    ax.set_title(f"{task.upper()} train: sentence overlap by label")
    fig.tight_layout()
    path = figure_dir / f"eda_{task}_overlap_by_label.pdf"
    fig.savefig(path)
    plt.close(fig)
    paths.append(str(path))
    return paths


def write_markdown(results: list[dict[str, Any]], path: Path) -> None:
    lines = ["# GLUE exploratory data analysis", ""]
    for task in results:
        lines += [
            f"## {task['task'].upper()}",
            "",
            (
                "| Split | Examples | Label balance | Median pair tokens | p95 | Max "
                f"| Truncated at {task['max_length']} |"
            ),
            "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
        ]
        for split, entry in task["splits"].items():
            balance = ", ".join(f"{k} {v:.1%}" for k, v in entry["label_proportions"].items())
            tokens = entry["pair_tokens"]
            lines.append(
                f"| {split} | {entry['examples']} | {balance} | {tokens['p50']:.0f} | "
                f"{tokens['p95']:.0f} | {tokens['max']:.0f} | "
                f"{entry['truncated_at_max_length']} ({entry['truncated_fraction']:.2%}) |"
            )
        lines += [
            "",
            (
                "Exact duplicate pairs shared by train and validation: "
                f"{task['train_validation_exact_duplicate_pairs']}."
            ),
            "",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "v1_deberta_rte.json",
        help="Supplies the tokenizer model id, revision, dataset name and max_length.",
    )
    parser.add_argument("--tasks", nargs="+", default=["rte", "mrpc"])
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "eda")
    parser.add_argument("--figure-dir", type=Path, default=PROJECT_ROOT / "figures" / "eda")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["id"], revision=config["model"].get("revision", "main"), use_fast=True
    )
    max_length = int(config["dataset"].get("max_length", 256))
    results = []
    figures: dict[str, list[str]] = {}
    for task in args.tasks:
        summary, series = analyze_task(task, config["dataset"]["name"], tokenizer, max_length)
        figures[task] = plot_task(task, series, max_length, args.figure_dir)
        results.append(summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "tokenizer": config["model"]["id"],
        "tokenizer_revision": config["model"].get("revision"),
        "tasks": results,
        "figures": figures,
    }
    (args.output_dir / "eda_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    write_markdown(results, args.output_dir / "eda_summary.md")
    print((args.output_dir / "eda_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
