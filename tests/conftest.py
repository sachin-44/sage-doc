import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def demo_set(tmp_path_factory):
    from sagedoc.demo_data import make_demo_set

    out = tmp_path_factory.mktemp("demo")
    rows = make_demo_set(out, n_docs=6, q_per_doc=4, inject_rate=0.5, seed=1)
    return out, rows
