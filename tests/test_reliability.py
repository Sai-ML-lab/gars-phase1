"""Offline tests for activation capture and layer ablation on a tiny DeBERTa-v2."""
import pytest
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import DebertaV2Config, DebertaV2ForSequenceClassification

from gars.evaluation import evaluate_sequence_classifier
from gars.reliability import (
    ablate_lora_layers,
    capture_lora_activation_scores,
    lora_modules_by_layer,
)


def _tiny_lora_model(seed: int = 0, randomize_b: bool = True) -> torch.nn.Module:
    torch.manual_seed(seed)
    config = DebertaV2Config(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        intermediate_size=48,
        max_position_embeddings=64,
        num_labels=2,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    base = DebertaV2ForSequenceClassification(config)
    model = get_peft_model(
        base,
        LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=["query_proj", "value_proj"],
        ),
    )
    if randomize_b:
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "lora_B" in name:
                    parameter.normal_(0.0, 0.5)
    model.eval()
    return model


def _batches(n_batches: int = 2, pad_last: bool = True) -> list[dict[str, torch.Tensor]]:
    generator = torch.Generator().manual_seed(1)
    output = []
    for index in range(n_batches):
        input_ids = torch.randint(1, 64, (3, 7), generator=generator)
        mask = torch.ones_like(input_ids)
        if pad_last and index == n_batches - 1:
            mask[:, -2:] = 0
            input_ids[:, -2:] = 0
        output.append(
            {
                "input_ids": input_ids,
                "attention_mask": mask,
                "labels": torch.tensor([0, 1, 1]),
            }
        )
    return output


def test_modules_are_grouped_per_layer() -> None:
    grouped = lora_modules_by_layer(_tiny_lora_model())

    assert sorted(grouped) == [0, 1, 2]
    assert all(len(modules) == 2 for modules in grouped.values())


def test_ablating_every_layer_reproduces_the_base_model_and_restores_scaling() -> None:
    model = _tiny_lora_model()
    batch = _batches(1, pad_last=False)[0]
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    with torch.no_grad():
        with_adapter = model(**inputs).logits
        with model.disable_adapter():
            base_only = model(**inputs).logits
        with ablate_lora_layers(model, [0, 1, 2]) as names:
            ablated = model(**inputs).logits
        restored = model(**inputs).logits

    assert len(names) == 6
    assert not torch.allclose(with_adapter, base_only)
    assert torch.allclose(ablated, base_only, atol=1e-6)
    assert torch.allclose(restored, with_adapter, atol=1e-6)


def test_ablation_restores_scaling_after_an_exception() -> None:
    model = _tiny_lora_model()
    before = {
        name: module.scaling["default"]
        for modules in lora_modules_by_layer(model).values()
        for name, module in modules
    }
    with pytest.raises(RuntimeError), ablate_lora_layers(model, [1]):
        raise RuntimeError("boom")
    after = {
        name: module.scaling["default"]
        for modules in lora_modules_by_layer(model).values()
        for name, module in modules
    }
    assert after == before


def test_ablation_rejects_unknown_layer() -> None:
    with pytest.raises(KeyError), ablate_lora_layers(_tiny_lora_model(), [7]):
        pass


def test_activation_capture_reports_zero_adapter_output_for_zero_b() -> None:
    model = _tiny_lora_model(randomize_b=False)

    scores = capture_lora_activation_scores(model, _batches(), torch.device("cpu"))

    assert scores["batches"] == 2
    assert all(value == 0.0 for value in scores["lora_output_by_layer"].values())
    assert all(value > 0.0 for value in scores["input_by_layer"].values())


def test_activation_capture_excludes_padding_tokens() -> None:
    model = _tiny_lora_model()

    scores = capture_lora_activation_scores(model, _batches(), torch.device("cpu"))

    expected_tokens = 3 * 7 + 3 * 5
    assert all(item["tokens"] == expected_tokens for item in scores["per_module"].values())
    assert all(value > 0.0 for value in scores["lora_output_by_layer"].values())


def test_activation_capture_removes_hooks() -> None:
    model = _tiny_lora_model()
    capture_lora_activation_scores(model, _batches(), torch.device("cpu"))

    for modules in lora_modules_by_layer(model).values():
        for _, module in modules:
            assert not module._forward_hooks


def test_evaluation_returns_aligned_per_example_records() -> None:
    model = _tiny_lora_model()

    metrics, records = evaluate_sequence_classifier(model, _batches(), torch.device("cpu"))

    assert metrics["num_examples"] == 6
    assert len(records["predictions"]) == len(records["labels"]) == 6
    assert len(records["example_loss"]) == 6
    assert sum(records["correct"]) / 6 == pytest.approx(metrics["accuracy"])
    assert metrics["mean_example_loss"] == pytest.approx(
        sum(records["example_loss"]) / 6, rel=1e-6
    )
