"""Deterministic GLUE sentence-pair loaders shared by the V2 analysis scripts."""
from __future__ import annotations

from typing import Any

from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding


def glue_pair_loader(
    config: dict[str, Any],
    tokenizer: Any,
    split_key: str,
    batch_size: int,
    max_examples: int | None = None,
) -> DataLoader:
    """Tokenize one configured split and return a non-shuffled loader.

    ``split_key`` is ``"train_split"`` or ``"validation_split"`` from the
    experiment config. Order is the dataset order, so example i is the same
    row in every evaluation that uses this function.
    """
    dataset_cfg = config["dataset"]
    default = "train" if split_key == "train_split" else "validation"
    split_name = dataset_cfg.get(split_key, default)
    raw = load_dataset(dataset_cfg["name"], dataset_cfg["config"])[split_name]
    if max_examples is not None:
        if max_examples < 1:
            raise ValueError("max_examples must be positive.")
        raw = raw.select(range(min(max_examples, len(raw))))
    required = {"sentence1", "sentence2", "label"}
    if not required.issubset(raw.column_names):
        raise ValueError("Expected a GLUE sentence-pair split with sentence1, sentence2, label.")

    def tokenize_batch(batch: dict[str, list[Any]]) -> dict[str, Any]:
        encoded = tokenizer(
            batch["sentence1"],
            batch["sentence2"],
            truncation=True,
            max_length=int(dataset_cfg.get("max_length", 256)),
        )
        encoded["label"] = batch["label"]
        return encoded

    tokenized = raw.map(
        tokenize_batch,
        batched=True,
        remove_columns=raw.column_names,
        desc=f"Tokenizing {dataset_cfg['config']} {split_name}",
    )
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    return DataLoader(
        tokenized,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        drop_last=False,
    )
