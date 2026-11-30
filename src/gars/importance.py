"""Gradient-importance collection for standard PEFT LoRA factors."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

import torch

_LAYER_PATTERN = re.compile(
    r"(?:^|\.)(?:layers|layer|h|block)\.(\d+)(?:\.|$)",
    flags=re.IGNORECASE,
)
_LORA_FACTOR_PATTERN = re.compile(r"lora_[AB](?:\.|$|_)", flags=re.IGNORECASE)


def transformer_layer_index(parameter_name: str) -> int | None:
    """Extract a Transformer block index from common HF module-name patterns."""
    match = _LAYER_PATTERN.search(parameter_name)
    return int(match.group(1)) if match else None


def collect_lora_layer_gradient_norms(
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
) -> dict[int, float]:
    """Compute a joint Frobenius gradient norm per Transformer block.

    All LoRA A/B gradient tensors attached to a block are treated as one
    concatenated gradient vector. The resulting norm is sqrt(sum_i ||grad_i||_F^2).
    Missing gradients are skipped; this should be called at a consistent optimizer
    boundary with the same model/module set on every captured step.
    """
    squared_norms: dict[int, float] = {}

    for name, parameter in named_parameters:
        if not _LORA_FACTOR_PATTERN.search(name):
            continue
        layer_id = transformer_layer_index(name)
        if layer_id is None or parameter.grad is None:
            continue
        grad = parameter.grad.detach()
        if not torch.isfinite(grad).all():
            raise ValueError(f"Non-finite LoRA gradient found in {name}.")
        norm = float(torch.linalg.vector_norm(grad.float()).item())
        squared_norms[layer_id] = squared_norms.get(layer_id, 0.0) + norm * norm

    return {
        layer_id: math.sqrt(value)
        for layer_id, value in sorted(squared_norms.items())
    }


def cyclically_shift_importance(
    importance_by_layer: dict[int, float],
    shift: int,
) -> dict[int, float]:
    """Reassign layer scores by a deterministic cyclic shift.

    For sorted layer IDs L, destination L[i] receives the original score from
    L[(i - shift) % len(L)]. A non-zero shift preserves the exact score
    multiset while changing its alignment with layer-specific spectra.
    """
    if not importance_by_layer:
        raise ValueError("importance_by_layer must not be empty.")
    if isinstance(shift, bool) or not isinstance(shift, int):
        raise TypeError("shift must be an integer.")
    layer_ids = sorted(int(layer_id) for layer_id in importance_by_layer)
    if len(layer_ids) != len(importance_by_layer):
        raise ValueError("Layer IDs must be unique after integer conversion.")
    if not 0 <= shift < len(layer_ids):
        raise ValueError(f"shift must be in [0, {len(layer_ids) - 1}].")

    original = {int(layer_id): float(value) for layer_id, value in importance_by_layer.items()}
    if any(not math.isfinite(value) or value < 0.0 for value in original.values()):
        raise ValueError("Importance values must be finite and non-negative.")

    return {
        destination: original[layer_ids[(index - shift) % len(layer_ids)]]
        for index, destination in enumerate(layer_ids)
    }


def depth_monotone_importance(
    importance_by_layer: dict[int, float],
) -> tuple[dict[int, float], str]:
    """Reassign the observed scores so they are monotone in Transformer depth.

    This is the depth-only control: it keeps the exact score multiset (like the
    cyclic-shift control) but discards every layer-specific detail except the
    overall depth trend. The direction follows the sign of the observed
    Spearman correlation between layer index and score (ties default to
    increasing with depth). Returns the reassigned scores and the direction.
    """
    if not importance_by_layer:
        raise ValueError("importance_by_layer must not be empty.")
    original = {int(layer_id): float(value) for layer_id, value in importance_by_layer.items()}
    if len(original) != len(importance_by_layer):
        raise ValueError("Layer IDs must be unique after integer conversion.")
    if any(not math.isfinite(value) or value < 0.0 for value in original.values()):
        raise ValueError("Importance values must be finite and non-negative.")

    layer_ids = sorted(original)
    scores = [original[layer_id] for layer_id in layer_ids]
    n = len(layer_ids)
    direction = "increasing_with_depth"
    if n > 1:
        def ranks(values: list[float]) -> list[float]:
            order = sorted(range(n), key=lambda i: values[i])
            out = [0.0] * n
            i = 0
            while i < n:
                j = i
                while j + 1 < n and values[order[j + 1]] == values[order[i]]:
                    j += 1
                average = (i + j) / 2.0
                for k in range(i, j + 1):
                    out[order[k]] = average
                i = j + 1
            return out

        score_ranks = ranks(scores)
        mean_rank = (n - 1) / 2.0
        covariance = sum(
            (index - mean_rank) * (score_ranks[index] - mean_rank) for index in range(n)
        )
        if covariance < 0:
            direction = "decreasing_with_depth"

    ordered_scores = sorted(scores, reverse=direction == "decreasing_with_depth")
    return dict(zip(layer_ids, ordered_scores, strict=True)), direction


class GradientImportanceAccumulator:
    """Accumulate per-step layer gradient norms over a fixed measurement window.

    This deliberately uses the arithmetic mean of per-step joint norms, not an
    EMA or an empirical-Fisher score. It is a transparent operationalisation of
    the proposal's live gradient magnitude and can later be ablated against EMA/Fisher.
    """

    def __init__(self) -> None:
        self._sum_by_layer: dict[int, float] = {}
        self._count_by_layer: dict[int, int] = {}
        self.steps_seen = 0

    def update(
        self,
        named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
    ) -> dict[int, float]:
        """Capture one optimizer-step's gradients and return the step-level scores."""
        step_scores = collect_lora_layer_gradient_norms(named_parameters)
        if not step_scores:
            raise ValueError("No LoRA A/B gradients were found in this capture step.")
        self.steps_seen += 1
        for layer_id, score in step_scores.items():
            self._sum_by_layer[layer_id] = self._sum_by_layer.get(layer_id, 0.0) + score
            self._count_by_layer[layer_id] = self._count_by_layer.get(layer_id, 0) + 1
        return step_scores

    def mean_scores(self) -> dict[int, float]:
        """Return the mean captured per-step norm for each observed layer."""
        return {
            layer_id: self._sum_by_layer[layer_id] / self._count_by_layer[layer_id]
            for layer_id in sorted(self._sum_by_layer)
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "steps_seen": self.steps_seen,
            "sum_by_layer": dict(self._sum_by_layer),
            "count_by_layer": dict(self._count_by_layer),
            "aggregation": "mean_of_per_step_joint_lora_factor_gradient_norms",
        }
