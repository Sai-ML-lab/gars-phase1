"""Round trip of the paste-friendly artefact bundle."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_round_trip(tmp_path: Path) -> None:
    export = _load("export_artifact_bundle")
    importer = _load("import_artifact_bundle")
    results = tmp_path / "src" / "results"
    (results / "v2" / "seed_42" / "gars" / "adapter").mkdir(parents=True)
    (results / "v2" / "seed_42" / "gars" / "adapter" / "adapter_config.json").write_text("{}")
    (results / "v2" / "seed_42" / "summary.json").write_text(json.dumps({"accuracy": 0.83}))
    (results / "v2" / "seed_42" / "gars" / "predictions.json").write_text(json.dumps({
        "labels": [0, 1], "predictions": [0, 0], "correct": [True, False],
        "example_loss": [0.123456789, 1.5], "positive_probability": [0.1234567, 0.4],
    }))
    files = export.collect(results)
    names = [name for name, _ in files]
    assert "results/v2/seed_42/summary.json" in names
    assert not any("adapter/" in name for name in names)
    parts, digest = export.split_parts(export.build_bundle(files), part_chars=64)
    assert len(parts) > 1
    pasted = "\n\nnoise\n".join(
        export.format_part(parts, digest, i) for i in reversed(range(len(parts)))
    )
    paste_file = tmp_path / "pasted.txt"
    paste_file.write_text(pasted)
    bundle, _ = importer.parse_parts(paste_file.read_text())
    assert bundle == export.build_bundle(files)

    broken = pasted.replace(parts[0][:10], "A" * 10, 1)
    with pytest.raises(ValueError):
        importer.parse_parts(broken)


def test_compact_predictions_keeps_what_tests_need() -> None:
    export = _load("export_artifact_bundle")
    compact = export._compact_predictions({
        "labels": [1, 0], "predictions": [1, 1], "correct": [True, False],
        "example_loss": [0.1, 2.0],
    })
    assert compact["correct"] == [True, False]
    assert compact["labels"] == [1, 0]
    assert compact["example_loss"] == [0.1, 2.0]
