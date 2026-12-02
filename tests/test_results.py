"""results/main_table.json is the table the README and the project page show: it must be exactly what the logged
metrics give, and the claims made from it must hold."""
import json
import math
from pathlib import Path

from scripts.make_results import build

ROOT = Path(__file__).resolve().parents[1]


def _load():
    return json.loads((ROOT / "results" / "main_table.json").read_text(encoding="utf-8"))


def test_main_table_matches_logged_metrics():
    assert build(ROOT / "results" / "runs" / "test") == _load()


def test_every_value_is_finite_or_explicitly_missing():
    for row in _load()["rows"]:
        for key, v in row["apd"].items():
            assert v is None or math.isfinite(v), (row["strategy"], key)
            assert row["status"][key] in {"ok", "oom", "not_run", "not_run_memory", "not_exported"}


def test_pair_claims():
    s = _load()["pair_summary"]
    assert s["pairs"] == 22          # 2 official modes x 11 test sets
    assert s["memwin_higher"] == 21
    assert s["lower_pairs"] == ["P4D HOT3D-500"]
    assert round(s["max_gain"], 2) == 0.64   # abstract: "up to 0.64 at 2000 frames"
    top = max(_load()["pairs"], key=lambda p: p["gain"])
    assert top["set"] == "ADT-long-2000*" and top["model"] == "P4D"


def test_readme_numbers_match_the_results():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    s = _load()["pair_summary"]
    top = max(_load()["pairs"], key=lambda p: p["gain"])
    assert f"{s['memwin_higher']} of {s['pairs']}" in readme
    assert f"+{top['gain']:.2f} APD" in readme
