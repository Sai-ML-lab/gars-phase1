"""Validation evaluation that also keeps per-example records for paired tests."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score


def evaluate_sequence_classifier(
    model: torch.nn.Module,
    loader: Any,
    device: torch.device,
) -> tuple[dict[str, float | int], dict[str, list[Any]]]:
    """Evaluate a classifier and return (summary metrics, per-example records).

    ``loss`` is the mean cross-entropy over validation examples (each batch is
    weighted by its size), so it matches the per-example losses used by the
    paired bootstrap and the layer-ablation analysis. ``mean_example_loss`` is
    kept as an alias for older readers. ``mean_batch_loss`` is the unweighted
    mean of per-batch means; it is the definition used by the V1 runs and
    differs from ``loss`` whenever the last batch is smaller than the others.
    The loader must not shuffle, so that example ``i`` is the same validation
    row for every policy and seed.
    """
    model.eval()
    batch_losses: list[float] = []
    example_losses: list[float] = []
    predictions: list[int] = []
    references: list[int] = []
    positive_probabilities: list[float] = []
    with torch.no_grad():
        for batch in loader:
            labels = batch["labels"].to(device)
            inputs = {key: value.to(device) for key, value in batch.items() if key != "labels"}
            outputs = model(**inputs, labels=labels)
            logits = outputs.logits.detach().float()
            if not bool(torch.isfinite(logits).all().item()):
                raise RuntimeError("Non-finite validation logits.")
            if not bool(torch.isfinite(outputs.loss).all().item()):
                raise RuntimeError("Non-finite validation loss.")
            batch_losses.append(float(outputs.loss.detach().float().cpu().item()))
            per_example = F.cross_entropy(logits, labels, reduction="none")
            example_losses.extend(per_example.cpu().tolist())
            predictions.extend(logits.argmax(dim=-1).cpu().tolist())
            references.extend(labels.cpu().tolist())
            if logits.shape[-1] == 2:
                positive_probabilities.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
    if not references:
        raise RuntimeError("Validation loader produced no examples.")
    metrics: dict[str, float | int] = {
        "loss": float(np.mean(example_losses)),
        "mean_example_loss": float(np.mean(example_losses)),
        "mean_batch_loss": float(np.mean(batch_losses)),
        "accuracy": float(accuracy_score(references, predictions)),
        "macro_f1": float(f1_score(references, predictions, average="macro")),
        "num_examples": len(references),
    }
    records: dict[str, list[Any]] = {
        "labels": [int(x) for x in references],
        "predictions": [int(x) for x in predictions],
        "correct": [bool(p == y) for p, y in zip(predictions, references, strict=True)],
        "example_loss": [float(x) for x in example_losses],
    }
    if positive_probabilities:
        records["positive_probability"] = [float(x) for x in positive_probabilities]
    return metrics, records


def loss_delta_vs_recorded(
    validation: Mapping[str, Any],
    recorded: Mapping[str, Any],
) -> tuple[float, str]:
    """Return ``validation`` loss minus a recorded reference loss, like for like.

    Records written before the per-example change store the unweighted mean of
    batch means under ``"loss"`` and have no ``"mean_batch_loss"`` field. For
    those, the new run's ``mean_batch_loss`` is compared instead, so the two
    loss definitions are never mixed. The second element names the definition
    that was used: ``"per_example"`` or ``"mean_batch"``.
    """
    if "mean_batch_loss" in recorded:
        return float(validation["loss"]) - float(recorded["loss"]), "per_example"
    if "mean_batch_loss" not in validation:
        # Both records are old-style: "loss" is the batch mean on both sides.
        return float(validation["loss"]) - float(recorded["loss"]), "mean_batch"
    return float(validation["mean_batch_loss"]) - float(recorded["loss"]), "mean_batch"
