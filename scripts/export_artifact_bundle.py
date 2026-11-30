"""Pack the small result artefacts into text that can be pasted from a terminal.

The experiment machine cannot push to Git or copy files off. This script
collects every small JSON/CSV/Markdown result under ``results/`` (never model
weights or tokenizer files), shrinks the per-example prediction files, packs
everything into a gzip tarball and prints it as base64 in numbered parts.
Paste the parts back and run ``scripts/import_artifact_bundle.py`` to unpack
them into the repository.

Usage on the experiment machine:
  python scripts/export_artifact_bundle.py --list          # what would be packed
  python scripts/export_artifact_bundle.py --part 1        # print part 1 of N
  python scripts/export_artifact_bundle.py --part 2        # ... and so on
Add --skip-predictions to every call for a much smaller summaries-only bundle.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KEEP_SUFFIXES = {".json", ".csv", ".md", ".txt"}
SKIP_DIR_NAMES = {"adapter", "parent_adapter", "checkpoints", "model_cache", "tokenizer"}
SKIP_FILE_NAMES = {
    "adapter_config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "added_tokens.json", "spm.model",
}
PREDICTION_FILE_NAMES = {"predictions.json", "validation_predictions.json"}
MAX_FILE_BYTES = 5_000_000
PART_CHARS = 40_000
MARKER = "GARS-BUNDLE"


def _compact_predictions(data: dict[str, Any]) -> dict[str, Any]:
    """Keep what the paired tests and calibration metrics need, rounded."""
    out: dict[str, Any] = {}
    for key, value in data.items():
        if key in {"labels", "predictions"}:
            out[key] = [int(x) for x in value]
        elif key == "correct":
            out[key] = [bool(x) for x in value]
        elif key == "example_loss":
            out[key] = [float(f"{float(x):.5g}") for x in value]
        elif key == "positive_probability":
            out[key] = [round(float(x), 5) for x in value]
        else:
            out[key] = value
    out["_compacted"] = True
    return out


def collect(root: Path, include_predictions: bool = True) -> list[tuple[str, bytes]]:
    files: list[tuple[str, bytes]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in KEEP_SUFFIXES:
            continue
        rel = path.relative_to(root.parent)
        if any(part in SKIP_DIR_NAMES for part in rel.parts[:-1]):
            continue
        if path.name in SKIP_FILE_NAMES or path.stat().st_size > MAX_FILE_BYTES:
            continue
        payload = path.read_bytes()
        if path.name in PREDICTION_FILE_NAMES:
            if not include_predictions:
                continue
            compact = _compact_predictions(json.loads(payload))
            payload = json.dumps(compact, separators=(",", ":")).encode()
        files.append((rel.as_posix(), payload))
    return files


def build_bundle(files: list[tuple[str, bytes]]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, payload in files:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            info.mtime = 0
            tar.addfile(info, io.BytesIO(payload))
    return gzip.compress(buffer.getvalue(), compresslevel=9, mtime=0)


def split_parts(bundle: bytes, part_chars: int = PART_CHARS) -> tuple[list[str], str]:
    text = base64.b64encode(bundle).decode()
    digest = hashlib.sha256(bundle).hexdigest()
    parts = [text[i:i + part_chars] for i in range(0, len(text), part_chars)] or [""]
    return parts, digest


def format_part(parts: list[str], digest: str, index: int) -> str:
    body = "\n".join(parts[index][i:i + 100] for i in range(0, len(parts[index]), 100))
    header = f"=== {MARKER} part {index + 1}/{len(parts)} sha256={digest} ==="
    footer = f"=== END {MARKER} part {index + 1}/{len(parts)} ==="
    return f"{header}\n{body}\n{footer}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--list", action="store_true", help="Print the manifest only.")
    parser.add_argument("--part", type=int, help="Print this part (1-based).")
    parser.add_argument("--part-chars", type=int, default=PART_CHARS)
    parser.add_argument("--skip-predictions", action="store_true",
                        help="Leave out per-example prediction files (much smaller).")
    args = parser.parse_args()

    files = collect(args.results_root, include_predictions=not args.skip_predictions)
    bundle = build_bundle(files)
    parts, digest = split_parts(bundle, args.part_chars)
    if args.list or args.part is None:
        for name, payload in files:
            print(f"{len(payload):>10,d}  {name}")
        print(f"{len(files)} files, {sum(len(p) for _, p in files):,d} bytes before compression")
        print(f"bundle: {len(bundle):,d} bytes gzip, {len(parts)} part(s) to paste, "
              f"sha256={digest}")
        return
    if not 1 <= args.part <= len(parts):
        raise SystemExit(f"--part must be between 1 and {len(parts)}.")
    print(format_part(parts, digest, args.part - 1))


if __name__ == "__main__":
    main()
