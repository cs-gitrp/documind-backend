"""The table eval's report (evals/tables/run.py): it writes, and the interval points the same way as the difference."""

from evals.tables import run as T


def test_the_report_writes_and_the_interval_agrees_with_the_difference():
    qs = [{"id": f"t{i}", "kind": "table"} for i in range(8)]
    rows = {False: [{"kind": "table", "correct": 0.0, "abstained": False, "value_in_answer": True} for _ in qs],
            True: [{"kind": "table", "correct": 1.0, "abstained": False, "value_in_answer": True} for _ in qs]}
    rep = T.summarize(qs, None, {c: rows["vision" in c] for c in T.CONDITIONS})
    d = rep["answers"]["scanned+vision vs scanned"]
    assert d["diff"] == 1 and d["ci"]["lo"] == d["ci"]["hi"] == 1          # page models help: both say +
    assert "+100% (95% CI +100% to +100%)" in T.to_markdown(rep, {})
