"""2.1 collection map (services/collection_map.py): documents' maps merged, citations keep their documents."""

import json
import uuid

from fastapi.testclient import TestClient

from main import app
from models.database import DocArtifact, Document, SessionLocal, init_db
from services import artifacts, collection_map, jobs

init_db()
client = TestClient(app)


def _node(nid, label, page=1, mentions=1):
    return {"id": nid, "label": label, "type": "concept", "description": f"{label} described", "support": "yes",
            "cites": [{"chunk_id": page, "page": page}], "mentions": mentions}


A = {"nodes": [_node("risk tolerance", "Risk tolerance"), _node("govern 1", "GOVERN 1"), _node("board", "Board")],
     "edges": [{"id": "x", "source": "board", "target": "risk tolerance", "label": "sets", "cites": [{"chunk_id": 3, "page": 2}]},
               {"id": "y", "source": "govern 1", "target": "board", "label": "involves", "cites": [{"chunk_id": 4, "page": 2}]}]}
B = {"nodes": [_node("risk tolerances", "Risk tolerances", 7), _node("govern 2", "GOVERN 2", 8), _node("board", "Board", 9),
               _node("ai system", "AI system", 9)],
     "edges": [{"id": "z", "source": "board", "target": "risk tolerances", "label": "sets", "cites": [{"chunk_id": 9, "page": 9}]},
               {"id": "w", "source": "ai system", "target": "govern 2", "label": "is governed by", "cites": [{"chunk_id": 8, "page": 8}]}]}


def test_maps_merge_across_documents_and_keep_where_each_part_came_from():
    g = collection_map.merge([("doc-a", A), ("doc-b", B)])
    by = {n["label"]: n for n in g["nodes"]}
    risk = next(n for n in g["nodes"] if n["label"].lower().startswith("risk tolerance"))
    assert risk["shared"] and sorted(risk["docs"]) == ["doc-a", "doc-b"]
    assert {(c["doc_id"], c["page"]) for c in risk["cites"]} == {("doc-a", 1), ("doc-b", 7)}
    assert {d["doc_id"] for d in risk["descriptions"]} == {"doc-a", "doc-b"}
    assert by["Board"]["shared"] and not by["AI system"]["shared"]
    assert "GOVERN 1" in by and "GOVERN 2" in by                       # different numbers never merge
    sets = next(e for e in g["edges"] if e["label"] == "sets")
    assert sets["shared"] and sorted(sets["docs"]) == ["doc-a", "doc-b"] and len(sets["cites"]) == 2
    assert g["shared_concepts"] == 2 and g["shared_links"] == 1
    assert all(n["cites"] for n in g["nodes"])                          # every node keeps a citation


def _doc(owner, name):
    with SessionLocal() as db:
        d = Document(id=str(uuid.uuid4()), filename=name, file_type="txt", file_size=10, status="indexed", client_id=owner)
        db.add(d)
        db.commit()
        return d.id


def _map_ready(doc_id, payload):
    kind = artifacts.KINDS["map"]
    with SessionLocal() as db:
        db.add(DocArtifact(doc_id=doc_id, kind="map", params_hash=artifacts.params_hash(kind, {}), params="{}",
                           status="ready", payload=json.dumps(payload)))
        db.commit()


def test_the_collection_map_starts_missing_maps_and_merges_ready_ones(monkeypatch):
    started = []
    monkeypatch.setattr(jobs, "submit", lambda artifact_id, build: started.append(artifact_id))
    me, them = str(uuid.uuid4()), str(uuid.uuid4())
    a, b, c = _doc(me, "csf.txt"), _doc(me, "rmf.txt"), _doc(me, "new.txt")
    _map_ready(a, A)
    _map_ready(b, B)
    col = client.post("/api/collections", json={"name": "Risk", "document_ids": [a, b, c]}, headers={"X-Client-Id": me}).json()

    looked = client.get(f"/api/collections/{col['id']}/map", headers={"X-Client-Id": me}).json()
    assert looked["status"] == "ready" and {d["status"] for d in looked["documents"]} == {"ready", "missing"} and not started
    assert looked["map"]["shared_concepts"] == 2

    made = client.post(f"/api/collections/{col['id']}/map", headers={"X-Client-Id": me}).json()
    assert made["status"] == "working" and len(started) == 1                 # only the missing map is started
    assert next(d for d in made["documents"] if d["id"] == c)["status"] == "working"
    assert made["map"]["nodes"]                                              # the ready part shows meanwhile
    assert client.get(f"/api/collections/{col['id']}/map", headers={"X-Client-Id": them}).status_code == 404
