"""M5 Models page: the summary served to the web app comes from measured results, with no gaps or placeholders."""

from fastapi.testclient import TestClient

from main import app
from models.database import init_db

init_db()


def test_models_page_lists_every_model_with_measured_numbers():
    c = TestClient(app)
    models = c.get("/api/eval/models").json()
    assert [m["id"] for m in models] == ["M1", "M2", "M3", "M4"]
    for m in models:
        assert m["name"] and m["role"] and m["license"] and m["status"] in ("in_use", "hybrid", "trained", "planned")
        if m["status"] == "planned":
            assert m["headline"] is None
            continue
        h = m["headline"]
        assert isinstance(h["model"], float) and isinstance(h["baseline"], float) and h["baseline_name"]
        assert all("?" not in f and "None" not in f for f in m["facts"])          # nothing unmeasured shown
    assert next(m for m in models if m["id"] == "M2")["status"] == "hybrid"
    assert next(m for m in models if m["id"] == "M3")["status"] == "trained"         # measured, not the default
    assert {m["id"] for m in models if m["hub"]} == {"M1", "M2", "M4"}          # the published ones; nothing else is linked
    assert c.get("/api/features").json()["features"]["models_page"] is True
