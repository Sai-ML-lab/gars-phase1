"""Offline end-to-end smoke test of the V2 Phase 1 pipeline on a tiny model.

It builds, in a temporary directory, a random 3-layer DeBERTa-v2 model, a
small word-level tokenizer and a synthetic GLUE-style sentence-pair dataset,
then runs every V2 stage exactly as the real commands do:

    train parents -> signal reliability -> budget sweep -> small-LoRA
    baseline -> paired statistics -> EDA

Nothing is downloaded and the numbers are meaningless; the point is that the
scripts run together and write the files the next stage expects. Use it after
any code change: ``python scripts/smoke_v2_pipeline.py``.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORDS = [f"w{i}" for i in range(60)]


def _write_dataset(root: Path, n_train: int, n_validation: int) -> None:
    rng = random.Random(0)
    for task in ("rte", "mrpc"):
        (root / task).mkdir(parents=True, exist_ok=True)
        for split, n in (("train", n_train), ("validation", n_validation)):
            with (root / task / f"{split}.csv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["sentence1", "sentence2", "label", "idx"])
                for idx in range(n):
                    label = rng.randint(0, 1)
                    s1 = " ".join(rng.choices(WORDS, k=rng.randint(4, 12)))
                    shared = s1.split()[: 3 if label == 0 else 1]
                    s2 = " ".join(shared + rng.choices(WORDS, k=rng.randint(2, 6)))
                    writer.writerow([s1, s2, label, idx])
    readme = ["---", "configs:"]
    for task in ("rte", "mrpc"):
        readme += [
            f"- config_name: {task}",
            "  data_files:",
            f"  - split: train\n    path: {task}/train.csv",
            f"  - split: validation\n    path: {task}/validation.csv",
        ]
    readme += ["---", "Synthetic smoke-test data."]
    (root / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")


def _write_model(root: Path) -> None:
    import torch
    from transformers import BertTokenizerFast, DebertaV2Config, DebertaV2ForSequenceClassification

    root.mkdir(parents=True, exist_ok=True)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]
    (root / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(root / "vocab.txt"), do_lower_case=False)
    tokenizer.save_pretrained(root)
    torch.manual_seed(0)
    config = DebertaV2Config(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        intermediate_size=48,
        max_position_embeddings=64,
        num_labels=2,
        pad_token_id=0,
    )
    DebertaV2ForSequenceClassification(config).save_pretrained(root)


def _config(model_dir: Path, data_dir: Path, task: str, rank: int) -> dict:
    return {
        "experiment_id": f"smoke_{task}_r{rank}",
        "model": {"id": str(model_dir), "revision": "main", "num_labels": 2},
        "dataset": {
            "name": str(data_dir),
            "config": task,
            "train_split": "train",
            "validation_split": "validation",
            "max_length": 32,
        },
        "seeds": [42, 123],
        "training": {
            "epochs": 2,
            "per_device_batch_size": 4,
            "gradient_accumulation_steps": 1,
            "learning_rate": 0.05,
            "weight_decay": 0.0,
            "adam_epsilon": 1e-8,
            "warmup_ratio": 0.1,
            "max_grad_norm": 1.0,
            "gradient_capture_last_optimizer_steps": 8,
        },
        "lora": {
            "rank": rank,
            "alpha": 2 * rank,
            "dropout": 0.0,
            "target_modules": ["query_proj", "value_proj"],
            "modules_to_save": ["classifier", "pooler"],
        },
        "gars": {
            "beta": 0.5,
            "tau_base_initial": 0.9,
            "tau_min": 0.8,
            "tau_max": 0.99,
            "min_rank": 1,
            "target_parameter_fraction": 0.6,
        },
    }


def _run(*args: str) -> None:
    print("$", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True, cwd=PROJECT_ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", type=Path, default=None,
                        help="Write into this directory instead of a temporary one.")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        work = args.keep or Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        data_dir, model_dir = work / "data", work / "model"
        _write_dataset(data_dir, n_train=48, n_validation=24)
        _write_model(model_dir)
        configs = {}
        for name, task, rank in (("parent", "rte", 8), ("small", "rte", 2)):
            path = work / f"config_{name}.json"
            path.write_text(json.dumps(_config(model_dir, data_dir, task, rank), indent=2))
            configs[name] = path
        results = work / "results"
        scripts = PROJECT_ROOT / "scripts"
        floating = "--allow-floating-revision"

        _run(str(PROJECT_ROOT / "experiments" / "train_parent_rte.py"),
             "--config", str(configs["parent"]), "--output-root", str(results / "parent"),
             "--device", "cpu")
        _run(str(scripts / "analyze_signal_reliability.py"), "--config", str(configs["parent"]),
             "--parent-root", str(results / "parent"),
             "--output-root", str(results / "reliability"), "--device", "cpu", floating)
        sweep_args = [
            str(scripts / "run_budget_sweep.py"), "--config", str(configs["parent"]),
            "--fractions", "0.60", "0.25", "--tau-min", "0.05", "--tau-max", "0.999999",
            "--parent-root", str(results / "parent"),
            "--reliability-root", str(results / "reliability"),
            "--output-root", str(results / "sweep"), "--device", "cpu", floating,
        ]
        _run(*sweep_args, "--dry-run")
        _run(*sweep_args)
        _run(str(PROJECT_ROOT / "experiments" / "train_parent_rte.py"),
             "--config", str(configs["small"]), "--output-root", str(results / "small_r2"),
             "--device", "cpu")
        _run(str(scripts / "analyze_paired_statistics.py"),
             "--sweep-root", str(results / "sweep"), "--n-resamples", "500",
             "--external", f"small_lora_r2:0.25:{results / 'small_r2'}")
        _run(str(scripts / "eda_glue.py"), "--config", str(configs["parent"]),
             "--output-dir", str(results / "eda"), "--figure-dir", str(results / "figures"))

        expected = [
            results / "reliability" / "summary.md",
            results / "reliability" / "seed_42" / "activation_importance.json",
            results / "sweep" / "frac_0p25" / "seed_123" / "activation_gars" / "predictions.json",
            results / "sweep" / "frac_0p60" / "seed_42" / "parent" / "predictions.json",
            results / "sweep" / "analysis" / "paired_statistics.md",
            results / "eda" / "eda_summary.md",
            results / "figures" / "eda_rte_token_lengths.pdf",
        ]
        missing = [str(p) for p in expected if not p.is_file()]
        if missing:
            raise SystemExit(f"Smoke test missing outputs: {missing}")
        stats = json.loads((results / "sweep" / "analysis" / "paired_statistics.json").read_text())
        comparators = stats["fractions"]["0.25"]["comparisons_vs_reference"]
        for name in ("uniform_local_energy", "global_singular_value", "depth_monotone_gars",
                     "activation_gars", "parent", "small_lora_r2"):
            if name not in comparators:
                raise SystemExit(f"Smoke test: comparator {name} missing at fraction 0.25.")
        print("\nSMOKE TEST PASSED: every V2 stage ran and wrote its outputs.", flush=True)


if __name__ == "__main__":
    main()
