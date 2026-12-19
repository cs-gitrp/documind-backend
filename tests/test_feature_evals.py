"""The Benchmarks page's feature evals: the eval queue's latest REPORT.json, or the snapshot when GitHub can't be reached."""

import httpx
from fastapi.testclient import TestClient

from main import app
from services import feature_evals as fe

client = TestClient(app)
ROW = {"feature": "Templates", "variant": None, "measure": "expected facts found", "k": 47, "n": 49, "lo": 0.86, "hi": 0.99,
       "models": ["gpt-oss-20b"], "date": "2026-12-11", "code": "6101e2f", "job": "templates"}


class _Resp:
    def __init__(self, data, status=200):
        self.data, self.status_code = data, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("bad", request=httpx.Request("GET", fe.URL), response=httpx.Response(self.status_code))

    def json(self):
        return self.data


def test_the_latest_report_is_served_and_kept_for_a_while(monkeypatch):
    fe._clear()
    calls = []
    monkeypatch.setattr(fe.httpx, "get", lambda url, **k: calls.append(url) or _Resp({"judge": "gpt-oss-120b", "rows": [ROW]}))
    body = client.get("/api/eval/features").json()
    assert body["source"] == "live" and body["rows"][0]["k"] == 47
    client.get("/api/eval/features")
    assert len(calls) == 1                                     # cached, not fetched on every visit
    fe._clear()


def test_without_github_the_snapshot_is_served_and_says_so(monkeypatch):
    fe._clear()

    def down(url, **k):
        raise httpx.ConnectError("no network")
    monkeypatch.setattr(fe.httpx, "get", down)
    body = client.get("/api/eval/features").json()
    assert body["source"] == "snapshot" and body["rows"] and all(r["feature"] and r["measure"] for r in body["rows"])
    fe._clear()


def test_a_report_in_the_wrong_shape_is_not_shown(monkeypatch):
    fe._clear()
    monkeypatch.setattr(fe.httpx, "get", lambda url, **k: _Resp({"rows": [{"oops": 1}]}))
    assert fe.latest()["source"] == "snapshot"
    fe._clear()
