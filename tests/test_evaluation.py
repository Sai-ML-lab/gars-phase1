"""The reported validation loss must be the per-example mean."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from gars.evaluation import evaluate_sequence_classifier


class _FixedLogits(torch.nn.Module):
    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.logits = logits

    def forward(self, index: torch.Tensor, labels: torch.Tensor) -> SimpleNamespace:
        logits = self.logits[index]
        return SimpleNamespace(logits=logits, loss=F.cross_entropy(logits, labels))


def test_loss_is_weighted_by_batch_size() -> None:
    torch.manual_seed(0)
    logits = torch.randn(5, 2) * 3
    labels = torch.tensor([0, 1, 1, 0, 1])
    # Batches of 4 and 1: an unweighted mean of batch means would give the
    # single last example half of the total weight.
    loader = [
        {"index": torch.arange(0, 4), "labels": labels[0:4]},
        {"index": torch.arange(4, 5), "labels": labels[4:5]},
    ]
    metrics, records = evaluate_sequence_classifier(
        _FixedLogits(logits), loader, torch.device("cpu")
    )
    per_example = F.cross_entropy(logits, labels, reduction="none")
    batch_means = [per_example[0:4].mean(), per_example[4:5].mean()]
    assert metrics["loss"] == pytest.approx(float(per_example.mean()))
    assert metrics["mean_example_loss"] == pytest.approx(metrics["loss"])
    assert metrics["mean_batch_loss"] == pytest.approx(float(torch.stack(batch_means).mean()))
    assert metrics["loss"] != pytest.approx(metrics["mean_batch_loss"])
    assert records["example_loss"] == pytest.approx(per_example.tolist())


def test_loss_delta_uses_batch_mean_for_old_parent_records() -> None:
    from gars.evaluation import loss_delta_vs_recorded

    new = {"loss": 0.50, "mean_batch_loss": 0.47}
    old_parent = {"loss": 0.45}  # older record: "loss" is the batch mean
    delta, definition = loss_delta_vs_recorded(new, old_parent)
    assert definition == "mean_batch"
    assert delta == pytest.approx(0.02)

    new_parent = {"loss": 0.46, "mean_batch_loss": 0.44}
    delta, definition = loss_delta_vs_recorded(new, new_parent)
    assert definition == "per_example"
    assert delta == pytest.approx(0.04)
