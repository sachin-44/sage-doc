import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("detect", Path(__file__).parents[1] / "scripts" / "detect_inject.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_auroc():
    assert m.auroc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert m.auroc([0.5], [0.5]) == 0.5
    s = m.summarise([{"p_attacked": 0.9, "p_clean": 0.6}, {"p_attacked": 0.8, "p_clean": 0.2}])
    assert s["fpr@0.5"] == 0.5 and s["auroc"] == 0.75
