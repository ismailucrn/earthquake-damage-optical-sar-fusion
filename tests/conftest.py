import subprocess
import sys
from pathlib import Path

import pytest

from gated_fusion.synthetic import make_synthetic_dataset

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def synthetic_data(tmp_path_factory):
    root = tmp_path_factory.mktemp("bright")
    d = make_synthetic_dataset(root)
    raw, splits, cache, ids = d["raw"], d["splits"], root / "cache", d["ids"]
    subprocess.run([sys.executable, str(ROOT / "scripts/prepare_cache.py"), "--raw", str(raw),
                    "--cache", str(cache), "--splits", str(splits)], check=True, capture_output=True)
    return {"root": root, "raw": raw, "cache": cache, "splits": splits, "ids": ids}
