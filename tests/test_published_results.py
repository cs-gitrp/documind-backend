"""The result files the Benchmarks page and the docs quote come from real runs: never from the tests' fake model."""

import json
from pathlib import Path

EVALS = Path(__file__).resolve().parents[1] / "evals"


def test_no_published_result_was_written_by_the_fake_model():
    fakes = [str(p.relative_to(EVALS)) for p in EVALS.rglob("*results*.json") if '"fake:' in p.read_text(encoding="utf-8")]
    assert not fakes, f"restore the real runs: {fakes}"


def test_the_visuals_tiles_have_something_to_show():
    d = json.loads((EVALS / "visuals" / "results.json").read_text(encoding="utf-8"))
    for part in ("diagrams", "pages"):
        s = d[part]["summary"]
        assert s["built"] > 0 and s["judged"] > 0 and s["supported"] is not None, part
