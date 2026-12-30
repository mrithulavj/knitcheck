import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from knitcheck.config import load_config  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    c = load_config()
    c["data"]["root"] = str(tmp_path / "data")
    c["synthetic"].update(n_train=8, n_val=4, n_test=4)
    return c
