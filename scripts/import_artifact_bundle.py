"""Unpack text pasted from ``scripts/export_artifact_bundle.py``.

Save every pasted part (in any order, with the header and footer lines) into one
text file, then run:
  python scripts/import_artifact_bundle.py pasted.txt            # check only
  python scripts/import_artifact_bundle.py pasted.txt --extract  # write files

The checksum printed by the exporter is verified before anything is written.
Files are only ever written below the repository's ``results/`` directory.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import re
import tarfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HEADER = re.compile(r"=== GARS-BUNDLE part (\d+)/(\d+) sha256=([0-9a-f]{64}) ===")
FOOTER = re.compile(r"=== END GARS-BUNDLE part (\d+)/(\d+) ===")


def parse_parts(text: str) -> tuple[bytes, str]:
    parts: dict[int, str] = {}
    totals: set[int] = set()
    digests: set[str] = set()
    current: int | None = None
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        header = HEADER.fullmatch(line)
        if header:
            current = int(header.group(1))
            totals.add(int(header.group(2)))
            digests.add(header.group(3))
            lines = []
            continue
        if FOOTER.fullmatch(line):
            if current is None:
                raise ValueError("Footer without a header.")
            parts[current] = "".join(lines)
            current = None
            continue
        if current is not None and line:
            lines.append(line)
    if len(totals) != 1 or len(digests) != 1:
        raise ValueError("Parts come from different bundles or none were found.")
    total = totals.pop()
    missing = sorted(set(range(1, total + 1)) - set(parts))
    if missing:
        raise ValueError(f"Missing part(s): {missing}")
    bundle = base64.b64decode("".join(parts[i] for i in range(1, total + 1)), validate=True)
    digest = digests.pop()
    if hashlib.sha256(bundle).hexdigest() != digest:
        raise ValueError("Checksum mismatch: a part was cut or altered while pasting.")
    return bundle, digest


def safe_members(tar: tarfile.TarFile) -> list[tarfile.TarInfo]:
    members = []
    for member in tar.getmembers():
        path = Path(member.name)
        if not member.isfile() or path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Refusing unsafe entry: {member.name}")
        if not path.parts or path.parts[0] != "results":
            raise ValueError(f"Entry outside results/: {member.name}")
        members.append(member)
    return members


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pasted", type=Path)
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--dest", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    bundle, digest = parse_parts(args.pasted.read_text(encoding="utf-8"))
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(bundle)), mode="r") as tar:
        members = safe_members(tar)
        for member in members:
            print(f"{member.size:>10,d}  {member.name}")
        print(f"{len(members)} files, checksum {digest} verified")
        if args.extract:
            for member in members:
                target = args.dest / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted = tar.extractfile(member)
                if extracted is None:
                    raise ValueError(f"Could not read {member.name}")
                target.write_bytes(extracted.read())
            print(f"Extracted into {args.dest / 'results'}")


if __name__ == "__main__":
    main()
