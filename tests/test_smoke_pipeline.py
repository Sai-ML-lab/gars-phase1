"""Opt-in end-to-end run of every V2 script on a tiny offline model (about 90 s on CPU).

Enable with GARS_RUN_SMOKE=1; it is skipped by default to keep the unit suite fast.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(os.environ.get("GARS_RUN_SMOKE") != "1", reason="set GARS_RUN_SMOKE=1")
def test_v2_pipeline_smoke() -> None:
    env = {**os.environ, "HF_DATASETS_OFFLINE": "1", "HF_HUB_OFFLINE": "1"}
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "smoke_v2_pipeline.py")],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert "SMOKE TEST PASSED" in result.stdout
