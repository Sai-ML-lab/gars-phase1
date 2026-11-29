"""Signal-reliability tools: activation capture and per-layer adapter ablation.

These functions operate on a loaded PEFT LoRA model. They do not modify any
adapter weights: ablation temporarily sets a module's LoRA scaling to zero
and always restores it, and activation capture only reads forward inputs.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any

import torch

from .importance import transformer_layer_index


def lora_modules_by_layer(
    model: torch.nn.Module,
    adapter: str = "default",
) -> dict[int, list[tuple[str, torch.nn.Module]]]:
    """Group adapted LoRA modules by Transformer block index."""
    grouped: dict[int, list[tuple[str, torch.nn.Module]]] = {}
    for name, module in model.named_modules():
        lora_a = getattr(module, "lora_A", None)
        lora_b = getattr(module, "lora_B", None)
        scaling = getattr(module, "scaling", None)
        if lora_a is None or lora_b is None or not isinstance(scaling, dict):
            continue
        if adapter not in lora_a:
            continue
        layer_id = transformer_layer_index(name)
        if layer_id is None:
            raise ValueError(f"Could not parse a Transformer block index from {name}.")
        grouped.setdefault(layer_id, []).append((name, module))
    if not grouped:
        raise ValueError(f"No LoRA modules with adapter {adapter!r} were found.")
    return dict(sorted(grouped.items()))


@contextmanager
def ablate_lora_layers(
    model: torch.nn.Module,
    layer_ids: Iterable[int],
    adapter: str = "default",
) -> Iterator[list[str]]:
    """Temporarily remove the LoRA update of every module in ``layer_ids``.

    Yields the names of the ablated modules. The original scaling values are
    restored on exit, including when an exception is raised.
    """
    grouped = lora_modules_by_layer(model, adapter=adapter)
    requested = sorted({int(layer_id) for layer_id in layer_ids})
    missing = [layer_id for layer_id in requested if layer_id not in grouped]
    if missing:
        raise KeyError(f"No LoRA modules for layers {missing}.")
    saved: list[tuple[torch.nn.Module, float]] = []
    names: list[str] = []
    try:
        for layer_id in requested:
            for name, module in grouped[layer_id]:
                saved.append((module, module.scaling[adapter]))
                module.scaling[adapter] = 0.0
                names.append(name)
        yield names
    finally:
        for module, value in saved:
            module.scaling[adapter] = value


class _TokenMask:
    """Holds the attention mask of the batch currently in the forward pass."""

    def __init__(self) -> None:
        self.mask: torch.Tensor | None = None


def capture_lora_activation_scores(
    model: torch.nn.Module,
    batches: Iterable[dict[str, torch.Tensor]],
    device: torch.device,
    adapter: str = "default",
) -> dict[str, Any]:
    """Measure per-layer activation statistics on non-padding tokens.

    Two layer scores are returned, each the root of the summed per-module mean
    squared token norm (the same joint-norm convention as the gradient score):

    * ``lora_output``: norm of the adapter's contribution scaling * B(A(x)),
      i.e. how much the trained adapter actually changes each projection.
    * ``input``: norm of the projection input x, the Act-LoRA style
      activation magnitude, independent of the adapter weights.

    Dropout is inactive because the model is put in eval mode.
    """
    grouped = lora_modules_by_layer(model, adapter=adapter)
    sums: dict[str, dict[str, float]] = {"lora_output": {}, "input": {}}
    tokens: dict[str, int] = {}
    layer_of: dict[str, int] = {}
    current = _TokenMask()
    handles = []

    def make_hook(name: str):
        def hook(module: torch.nn.Module, inputs: tuple[Any, ...], _output: Any) -> None:
            x = inputs[0].detach()
            lora_out = module.lora_B[adapter](module.lora_A[adapter](x)) * float(
                module.scaling[adapter]
            )
            x_sq = x.float().pow(2).sum(dim=-1)
            out_sq = lora_out.float().pow(2).sum(dim=-1)
            mask = current.mask
            if mask is not None and mask.shape == x_sq.shape:
                valid = mask.to(dtype=torch.bool)
                x_sq = x_sq[valid]
                out_sq = out_sq[valid]
            sums["input"][name] = sums["input"].get(name, 0.0) + float(x_sq.sum().item())
            sums["lora_output"][name] = sums["lora_output"].get(name, 0.0) + float(
                out_sq.sum().item()
            )
            tokens[name] = tokens.get(name, 0) + int(x_sq.numel())

        return hook

    for layer_id, modules in grouped.items():
        for name, module in modules:
            layer_of[name] = layer_id
            handles.append(module.register_forward_hook(make_hook(name)))

    model.eval()
    batch_count = 0
    try:
        with torch.no_grad():
            for batch in batches:
                inputs = {
                    key: value.to(device)
                    for key, value in batch.items()
                    if key not in {"labels", "label"}
                }
                current.mask = inputs.get("attention_mask")
                model(**inputs)
                batch_count += 1
    finally:
        for handle in handles:
            handle.remove()
        current.mask = None

    if batch_count == 0 or not tokens:
        raise RuntimeError("Activation capture saw no batches.")

    per_module: dict[str, dict[str, Any]] = {}
    by_layer: dict[str, dict[int, float]] = {"lora_output": {}, "input": {}}
    for name, count in sorted(tokens.items()):
        if count == 0:
            raise RuntimeError(f"No valid tokens recorded for {name}.")
        mean_sq = {kind: sums[kind][name] / count for kind in sums}
        per_module[name] = {
            "layer_id": layer_of[name],
            "tokens": count,
            "lora_output_mean_squared_norm": mean_sq["lora_output"],
            "input_mean_squared_norm": mean_sq["input"],
        }
        layer = layer_of[name]
        for kind, scores in by_layer.items():
            scores[layer] = scores.get(layer, 0.0) + mean_sq[kind]

    return {
        "batches": batch_count,
        "lora_output_by_layer": {
            layer: math.sqrt(value) for layer, value in sorted(by_layer["lora_output"].items())
        },
        "input_by_layer": {
            layer: math.sqrt(value) for layer, value in sorted(by_layer["input"].items())
        },
        "per_module": per_module,
    }
