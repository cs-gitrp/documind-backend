"""Phase 4 (See): S3 concept map assembly and artifact. LLM calls are faked; quality lives in evals/maps."""

import json
import uuid

import pytest

from models.database import Document, SessionLocal, init_db
from services import artifacts, concept_map, structured
from services.concept_map import Concept, Link, MapPart

init_db()
W = [{"chunk": "Northwind's Atlas platform drives revenue.", "page": 1, "chunk_id": 0},
     {"chunk": "EU rules may require a Frankfurt region.", "page": 2, "chunk_id": 1}]


def _part(concepts, links):
    return MapPart(concepts=[Concept(name=n, kind=k, description=d, cites=c, support="yes") for n, k, d, c in concepts],
                   links=[Link(source=s, target=t, label=lbl, cites=c, support="yes") for s, t, lbl, c in links])


def test_names_merge_across_windows_and_links_follow():
    a = _part([("Atlas platform", "product", "The data platform.", [1]), ("Northwind", "organization", "The company.", [1])],
              [("Atlas platform", "Northwind", "drives revenue of", [1])])
    b = _part([("the Atlas Platform", "product", "Drives growth.", [1]), ("EU rules", "event", "Pending rules.", [2]),
               ("Frankfurt region", "place", "A data region.", [2])],
              [("EU rules", "Frankfurt region", "may require", [2]), ("Ghost", "Northwind", "haunts", [1])])
    g = concept_map.assemble([(a, W), (b, W)])
    atlas = next(n for n in g["nodes"] if n["id"] == "atlas platform")
    assert atlas["mentions"] == 2 and atlas["cites"] == [{"chunk_id": 0, "page": 1}]
    pairs = {(e["source"], e["target"], e["label"]) for e in g["edges"]}
    assert pairs == {("atlas platform", "northwind", "drives revenue of"), ("eu rule", "frankfurt region", "may require")}
    assert g["communities"] == 2                                    # two disconnected topics
    community = {n["id"]: n["community"] for n in g["nodes"]}
    assert community["eu rule"] == community["frankfurt region"] != community["atlas platform"] == community["northwind"]


def test_names_that_differ_by_a_number_never_merge():
    p = _part([("GOVERN 1", "concept", "First category.", [1]), ("GOVERN 2", "concept", "Second category.", [1])],
              [("GOVERN 1", "GOVERN 2", "precedes", [1])])
    assert {n["label"] for n in concept_map.assemble([(p, W)])["nodes"]} == {"GOVERN 1", "GOVERN 2"}


def test_unlinked_one_off_concepts_are_left_out_and_the_map_is_capped(monkeypatch):
    monkeypatch.setattr(concept_map, "MAX_NODES", 3)
    p = _part([(f"Concept {i}", "concept", "Something.", [1]) for i in range(6)],
              [("Concept 0", "Concept 1", "leads to", [1]), ("Concept 1", "Concept 2", "leads to", [1]),
               ("Concept 2", "Concept 3", "leads to", [1])])
    g = concept_map.assemble([(p, W)])
    assert len(g["nodes"]) == 3 and g["total_concepts"] >= 4
    kept = {n["id"] for n in g["nodes"]}
    assert all(e["source"] in kept and e["target"] in kept for e in g["edges"])


def test_map_artifact_builds_from_verified_windows(monkeypatch, tmp_path):
    import config

    doc_id = str(uuid.uuid4())
    (tmp_path / f"{doc_id}_meta.json").write_text(json.dumps({"chunks": [w["chunk"] for w in W], "pages": [1, 2]}))
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path)
    part = _part([("Atlas platform", "product", "The data platform.", [1]), ("Northwind", "organization", "The company.", [1])],
                 [("Atlas platform", "Northwind", "drives revenue of", [1])])
    monkeypatch.setattr(structured, "generate", lambda *a, **k: structured.Result(data=part, models=["fake"], verified=True,
                                                                                   dropped_unsupported=2))
    monkeypatch.setattr(concept_map, "_hints", lambda w: "")
    monkeypatch.setattr(concept_map, "RETRY_WAIT", 0)
    from services import jobs

    monkeypatch.setattr(jobs, "submit", lambda artifact_id, build: jobs.run(artifact_id, build))     # no thread pool race
    db = SessionLocal()
    doc = Document(id=doc_id, filename="n.txt", file_type="txt", status="indexed", client_id="c")
    db.add(doc)
    db.commit()
    row = artifacts.request(db, doc, "map", {})
    db.refresh(row)
    assert row.status == "ready", row.error
    payload = json.loads(row.payload)
    db.close()
    assert row.status == "ready" and len(payload["nodes"]) == 2 and payload["stats"]["dropped_unsupported"] == 2


@pytest.mark.parametrize("name,key", [("The Risks", "risk"), ("AI RMF", "ai rmf"), ("EU data-residency rules", "eu data residency rule")])
def test_concept_names_normalise(name, key):
    assert concept_map.normalise(name) == key


def test_a_failed_window_is_retried_once(monkeypatch):
    calls = []
    part = _part([("Northwind", "organization", "The company.", [1])], [])

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise structured.StructuredError("the language model is unavailable right now")
        return structured.Result(data=part, verified=True)

    monkeypatch.setattr(structured, "generate", flaky)
    monkeypatch.setattr(concept_map, "RETRY_WAIT", 0)
    assert concept_map._generate_window("task", W, 0).data is part and len(calls) == 2


# ── S4 visual answers ──

from services import visual  # noqa: E402

P = [{"chunk": "Step one: file the claim by 15 June 2026. Then the insurer reviews it.", "page": 1, "chunk_id": 0},
     {"chunk": "Approved claims are paid within 30 days; on 1 July 2026 the new form starts.", "page": 2, "chunk_id": 1}]


@pytest.mark.parametrize("q,kind", [
    ("Draw a flowchart of the claim process", "flow"),
    ("timeline of the contract milestones please", "timeline"),
    ("Compare the gold and silver plans in a table", "table"),
    ("Put the three risks in a table", "table"),
    ("what are the steps, as a flowchart vs the old process in a table", "table"),
])
def test_visual_kind(q, kind):
    assert visual.kind_for(q) == kind


def _gen(data):
    return lambda schema, task, passages, **k: structured.Result(data=data, verified=True)


def test_timeline_keeps_only_dates_written_in_the_passage(monkeypatch):
    data = visual.Timeline(title="Claims", events=[
        visual.Event(date="15 June 2026", text="Claim deadline", cites=[1]),
        visual.Event(date="1 July 2026", text="New form starts", cites=[2]),
        visual.Event(date="March 2027", text="Invented date", cites=[2])])
    monkeypatch.setattr(structured, "generate", _gen(data))
    v = visual.build("timeline of the claim dates", P)
    assert [e["date"] for e in v["events"]] == ["15 June 2026", "1 July 2026"] and v["dropped"] == 1
    assert "- **15 June 2026**: Claim deadline [1]" in v["markdown"]


def test_flow_without_arrows_follows_step_order_and_table_drops_ragged_rows(monkeypatch):
    flow = visual.Flow(title="Claims", steps=[visual.Step(id="a", text="File the claim", cites=[1]),
                                              visual.Step(id="b", text="Insurer reviews it", cites=[1])], arrows=[])
    monkeypatch.setattr(structured, "generate", _gen(flow))
    v = visual.build("flowchart of the claim process", P)
    assert v["arrows"] == [{"from": "a", "to": "b", "label": ""}] and v["markdown"].startswith("**Claims**\n\n1. File the claim [1]")
    table = visual.Table(title="Plans", columns=["Plan", "Price"], rows=[visual.Row(cells=["Gold", "$10"], cites=[1]),
                                                                         visual.Row(cells=["Silver"], cites=[1])])
    monkeypatch.setattr(structured, "generate", _gen(table))
    v = visual.build("compare the plans in a table", P)
    assert len(v["rows"]) == 1 and "| Gold | $10 [1] |" in v["markdown"]


def test_chat_sends_the_visual_and_saves_it_and_falls_back_to_text(monkeypatch):
    from fastapi.testclient import TestClient

    import routers.chat as chat
    from main import app
    from services import intent

    monkeypatch.setattr(intent, "classify", lambda text: intent.Intent("visual", 0.9, "model", 1.0))
    monkeypatch.setattr(chat, "retrieve_hybrid", lambda *a, **k: [{**p, "rerank_score": 0.9, "rrf_score": 0.02} for p in P])
    monkeypatch.setattr(chat, "stream_response", lambda m, t: iter(["Text answer [1]."]))
    flow = visual.Flow(title="Claims", steps=[visual.Step(id="a", text="File the claim", cites=[1]),
                                              visual.Step(id="b", text="Insurer reviews it", cites=[1])], arrows=[])
    monkeypatch.setattr(structured, "generate", _gen(flow))
    db = SessionLocal()
    d = Document(id=str(uuid.uuid4()), filename="p.txt", file_type="txt", status="indexed", client_id="see")
    db.add(d)
    db.commit()
    doc_id = d.id
    db.close()
    c = TestClient(app)
    body = c.post("/api/chat/", json={"query": "Draw a flowchart of the claim process", "document_id": doc_id, "mode": "auto"},
                  headers={"X-Client-Id": "see"}).text
    v = json.loads(body.split("⟦visual ", 1)[1].split("⟧", 1)[0])
    assert v["kind"] == "flow" and "1. File the claim [1]" in body and "Text answer" not in body
    sid = body.split("__SESSION_ID__", 1)[1].split("__SOURCES__", 1)[0]
    assert c.get(f"/api/chat/sessions/{sid}", headers={"X-Client-Id": "see"}).json()[-1]["visual"]["kind"] == "flow"
    # Nothing usable (e.g. all steps uncited): the ordinary text answer (cache off: the same question would hit it).
    monkeypatch.setenv("FEATURE_ANSWER_CACHE", "0")
    monkeypatch.setattr(structured, "generate", _gen(visual.Flow(title="x", steps=[], arrows=[])))
    body = c.post("/api/chat/", json={"query": "Draw a flowchart of the claim process", "document_id": doc_id, "mode": "auto"},
                  headers={"X-Client-Id": "see"}).text
    assert "⟦visual" not in body and "Text answer [1]." in body


def test_acronyms_and_function_names_merge_and_vague_links_drop():
    p = _part([("Artificial Intelligence Risk Management Framework", "document", "The framework.", [1]),
               ("AI RMF", "document", "The framework, short.", [1]), ("AI RMF", "document", "Again.", [2]),
               ("Measure function", "process", "Measures risk.", [1]), ("MEASURE", "process", "Measures.", [2]),
               ("Gina Raimondo", "person", "Secretary of Commerce.", [1])],
              [("Artificial Intelligence Risk Management Framework", "Measure function", "includes", [1]),
               ("AI RMF", "Gina Raimondo", "mentions", [1])])
    g = concept_map.assemble([(p, W)])
    labels = {n["label"] for n in g["nodes"]}
    assert "AI RMF" in labels and "Artificial Intelligence Risk Management Framework" not in labels
    assert len([n for n in g["nodes"] if n["type"] == "process"]) == 1
    assert [(e["source"], e["label"]) for e in g["edges"]] == [("ai rmf", "includes")]


def test_an_unverifiable_window_is_retried_then_left_out(monkeypatch):
    part = _part([("Northwind", "organization", "The company.", [1])], [])
    monkeypatch.setattr(structured, "generate", lambda *a, **k: structured.Result(data=part, verified=False))
    monkeypatch.setattr(concept_map, "RETRY_WAIT", 0)
    assert concept_map._generate_window("task", W, 0) is None


def test_phase_4_flags_are_registered_at_startup():
    """A flag registered lazily reads as off until first use (happened twice): import the app, check the list."""
    from fastapi.testclient import TestClient

    from main import app

    flags = TestClient(app).get("/api/features").json()["features"]
    assert flags["concept_map"] is True and flags["visual_answers"] is True


def test_timeline_events_are_sorted_in_time():
    ev = [visual.Event(date=d, text="x", cites=[1]) for d in
          ["July", "31 March 2027", "12 August 2026", "end of September", "15 December 2026", "Q4 2026"]]
    assert [e.date for e in visual.chronological(ev)] == \
        ["July", "12 August 2026", "end of September", "Q4 2026", "15 December 2026", "31 March 2027"]


# ── S5 charts from the document's numbers ──

R = [{"chunk": "Revenue was 41.0 million dollars in Q1 2026, 44,5 in nothing, 45.1 million dollars in Q2 2026.", "page": 1, "chunk_id": 0},
     {"chunk": "Q3 2026 revenue reached 48.2 million dollars.", "page": 2, "chunk_id": 1}]


def test_chart_kind_and_number_check():
    assert visual.kind_for("Chart the revenue by quarter") == "chart"
    assert visual.kind_for("Draw a flowchart of the process") == "flow"
    assert visual.number_in_passages("48.2 million dollars", [2], R) == 48.2
    assert visual.number_in_passages("48.5 million dollars", [2], R) is None          # not written there
    assert visual.number_in_passages("48.2 million dollars", [1], R) is None          # written, but not in the cited passage


def test_chart_keeps_only_verbatim_numbers_and_orders_periods(monkeypatch):
    data = visual.Chart(title="Revenue", measure="Revenue", unit="million dollars", points=[
        visual.Point(label="Q3 2026", value="48.2 million dollars", cites=[2]),
        visual.Point(label="Q1 2026", value="41.0 million dollars", cites=[1]),
        visual.Point(label="Q2 2026", value="45.1 million dollars", cites=[1]),
        visual.Point(label="Q4 2026", value="52 million dollars", cites=[2])])          # invented: dropped
    monkeypatch.setattr(structured, "generate", _gen(data))
    v = visual.build("Chart the revenue by quarter", R)
    assert v["chart"] == "line" and [p["label"] for p in v["points"]] == ["Q1 2026", "Q2 2026", "Q3 2026"]
    assert [p["value"] for p in v["points"]] == [41.0, 45.1, 48.2] and v["dropped"] == 1
    assert "| Q3 2026 | 48.2 million dollars [2] |" in v["markdown"]


def test_chart_refuses_mixed_scales(monkeypatch):
    data = visual.Chart(title="x", measure="Revenue", unit="dollars", points=[
        visual.Point(label="A", value="41.0 million", cites=[1]), visual.Point(label="B", value="48.2 billion", cites=[2])])
    monkeypatch.setattr(structured, "generate", _gen(data))
    assert visual.build("chart revenue by segment", [R[0], {"chunk": "B made 48.2 billion.", "page": 2, "chunk_id": 1}]) is None


# ── U2 reading level ──

def test_reading_level_rules_only_for_simple_and_expert():
    from services.conversation import LEVEL_RULES, Turn, extra_rules
    from services.llm import build_messages

    chunks = [{"chunk": "Revenue was 48.2 million dollars.", "page": 1, "chunk_id": 0}]
    prompts = {}
    for level in ("simple", "standard", "expert"):
        t = Turn("What was revenue?", "What was revenue?", False, [], level=level)
        prompts[level] = build_messages(t.question, chunks, "balanced", turn=t)[0][-1]["content"]
    plain = build_messages("What was revenue?", chunks, "balanced")[0][-1]["content"]
    assert extra_rules(Turn("q", "q", False, [])) == ""                        # standard: no rule at all
    assert LEVEL_RULES["simple"][:40] in prompts["simple"] and LEVEL_RULES["expert"][:40] in prompts["expert"]
    assert "everyday words" not in prompts["standard"] and "expert reader" not in prompts["standard"]
    # A standard first turn builds exactly the prompt a request without the feature builds (frozen benchmark).
    import re

    fence = re.compile(r"<<[^>]*>>|[0-9a-f]{12,}")
    assert fence.sub("", prompts["standard"]) == fence.sub("", plain)


def test_chat_passes_the_reading_level_to_the_answer(monkeypatch):
    from fastapi.testclient import TestClient

    import routers.chat as chat
    from main import app

    seen = {}

    def fake_build(question, chunks, response_mode="balanced", fence=None, turn=None):
        seen["level"] = turn.level
        raise RuntimeError("stop")

    monkeypatch.setattr(chat, "build_messages", fake_build)
    monkeypatch.setattr(chat, "retrieve_hybrid", lambda *a, **k: [{**P[0], "rerank_score": 0.9, "rrf_score": 0.02}])
    db = SessionLocal()
    d = Document(id=str(uuid.uuid4()), filename="p.txt", file_type="txt", status="indexed", client_id="see")
    db.add(d)
    db.commit()
    doc_id = d.id
    db.close()
    with pytest.raises(RuntimeError):
        TestClient(app).post("/api/chat/", json={"query": "What is the deadline?", "document_id": doc_id, "level": "simple"},
                             headers={"X-Client-Id": "see"})
    assert seen["level"] == "simple"


# ── U3 study mode ──

def test_study_set_keeps_valid_verified_questions_and_cards(monkeypatch, tmp_path):
    import config
    from services import jobs, study

    doc_id = str(uuid.uuid4())
    (tmp_path / f"{doc_id}_meta.json").write_text(json.dumps({"chunks": [p["chunk"] for p in P], "pages": [1, 2]}))
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path)
    data = study.StudySet(
        questions=[study.QuizQuestion(question="When is the claim deadline?", options=["15 June 2026", "1 July 2026", "30 days", "Never"],
                                      answer=0, explanation="Claims must be filed by 15 June 2026.", cites=[1], support="yes"),
                   study.QuizQuestion(question="Bad options", options=["A", "A", "B", "C"], answer=1, explanation="x", cites=[1])],
        cards=[study.Flashcard(front="Claim deadline", back="15 June 2026", cites=[1], support="yes")])
    monkeypatch.setattr(structured, "generate", lambda *a, **k: structured.Result(data=data, verified=True, dropped_unsupported=1))
    out = study.build(doc_id, lambda *a, **k: None).payload
    assert len(out["questions"]) == 1 and out["questions"][0]["cites"] == [{"chunk_id": 0, "page": 1}]
    assert out["stats"]["dropped_malformed"] == 1 and out["stats"]["dropped_unsupported"] == 1 and len(out["cards"]) == 1
    # Unchecked material is never shown.
    monkeypatch.setattr(structured, "generate", lambda *a, **k: structured.Result(data=data, verified=False))
    with pytest.raises(jobs.UserFacingError):
        study.build(doc_id, lambda *a, **k: None)


def test_the_checked_claim_includes_the_correct_answer():
    from services import study

    q = study.QuizQuestion(question="When is the deadline?", options=["May", "June", "July", "Never"], answer=1,
                           explanation="It is in June.", cites=[1])
    assert q.claim() == "When is the deadline? Answer: June. It is in June."


# ── Visuals 2: diagrams ──

@pytest.mark.parametrize("q,kind,layout", [
    ("a visual arrow diagram", "diagram", None),
    ("draw the architecture of the system", "diagram", "layers"),
    ("show the hierarchy as a tree", "diagram", "tree"),
    ("mind map of the key ideas", "diagram", "mindmap"),
    ("sketch the process", "flow", None),
    ("put the components in a table", "table", None),
])
def test_diagram_kind_and_named_layout(q, kind, layout):
    assert visual.kind_for(q) == kind and visual.layout_for(q) == layout


def test_diagram_drops_empty_groups_and_dangling_links_and_reads_as_text(monkeypatch):
    scene = visual.Scene(title="Claims system", layout="layers", groups=[
        visual.Group(id="g1", title="Front office", boxes=[visual.Box(id="b1", title="Claim form", detail="filed by 15 June", cites=[1]),
                                                           visual.Box(id="b2", title="Portal", cites=[1])]),
        visual.Group(id="g2", title="Empty", boxes=[]),
        visual.Group(id="g3", title="Insurer", boxes=[visual.Box(id="b3", title="Review", detail="checks each claim", cites=[1]),
                                                      visual.Box(id="b1", title="Duplicate id", cites=[2])])],
        links=[visual.Link(source="b1", target="b3", label="submit", says="The claim goes to the insurer for review.", cites=[1]),
               visual.Link(source="b1", target="zz", says="Dangling.", cites=[1]),
               visual.Link(source="b1", target="b3", says="Repeated.", cites=[1])])
    monkeypatch.setattr(structured, "generate", _gen(scene))
    v = visual.build("draw the claims system as a tree", P)
    assert v["kind"] == "diagram" and v["layout"] == "tree"                  # the user's named layout wins
    assert [g["id"] for g in v["groups"]] == ["g1", "g3"] and [b["id"] for b in v["groups"][1]["boxes"]] == ["b3"]
    assert v["links"] == [{"from": "b1", "to": "b3", "label": "submit", "says": "The claim goes to the insurer for review.",
                           "cites": [1], "support": None}]
    assert "  - Claim form: filed by 15 June [1]" in v["markdown"] and "- Claim form → Review (submit): The claim goes" in v["markdown"]


def test_a_diagram_with_too_little_left_falls_back_to_text(monkeypatch):
    scene = visual.Scene(title="x", layout="layers", groups=[visual.Group(id="g1", title="A", boxes=[visual.Box(id="b1", title="One", cites=[1])])])
    monkeypatch.setattr(structured, "generate", _gen(scene))
    assert visual.build("diagram of it", P) is None


def test_a_follow_up_edits_the_diagram_above(monkeypatch):
    from fastapi.testclient import TestClient

    import routers.chat as chat
    from main import app
    from services import brief, intent

    extra = {"chunk": "Paid claims are archived for seven years.", "page": 3, "chunk_id": 2}
    monkeypatch.setenv("FEATURE_ANSWER_CACHE", "0")
    monkeypatch.setattr(intent, "classify", lambda text: intent.Intent("visual", 0.9, "model", 1.0))
    found = list(P)                                   # what search returns: the first question finds P only
    monkeypatch.setattr(chat, "retrieve_hybrid", lambda *a, **k: [{**p, "rerank_score": 0.9, "rrf_score": 0.02} for p in found])
    monkeypatch.setattr(brief, "load_chunks", lambda doc_id, *a, **k: [*P, extra])
    scene = visual.Scene(title="Claims", layout="layers", groups=[
        visual.Group(id="g1", title="Customer", boxes=[visual.Box(id="b1", title="Claim form", cites=[1]), visual.Box(id="b2", title="Deadline", cites=[1])]),
        visual.Group(id="g2", title="Insurer", boxes=[visual.Box(id="b3", title="Review", cites=[1])])])
    monkeypatch.setattr(structured, "generate", _gen(scene))
    db = SessionLocal()
    d = Document(id=str(uuid.uuid4()), filename="p.txt", file_type="txt", status="indexed", client_id="see-edit")
    db.add(d)
    db.commit()
    doc_id = d.id
    db.close()
    c = TestClient(app)
    h = {"X-Client-Id": "see-edit"}
    body = c.post("/api/chat/", json={"query": "draw the architecture", "document_id": doc_id, "mode": "auto"}, headers=h).text
    sid = body.split("__SESSION_ID__", 1)[1].split("__SOURCES__", 1)[0]
    first = json.loads(body.split("__SOURCES__", 1)[1])

    # a layout change: the same checked diagram, no model call
    monkeypatch.setattr(structured, "generate", lambda *a, **k: pytest.fail("no model call for a layout change"))
    body = c.post("/api/chat/", json={"query": "make it a tree", "document_id": doc_id, "session_id": sid, "mode": "auto"}, headers=h).text
    v = json.loads(body.split("⟦visual ", 1)[1].split("⟧", 1)[0])
    assert v["layout"] == "tree" and v["revised"] and [g["id"] for g in v["groups"]] == ["g1", "g2"]
    assert "Editing the diagram above" in body

    # a content edit: the old passages first (same numbers), the new one after; the model sees the current diagram
    seen = {}

    def revise(schema, task, passages, **k):
        seen.update(task=task, passages=passages)
        return structured.Result(data=scene.model_copy(update={"layout": "tree"}), verified=True)

    monkeypatch.setattr(structured, "generate", revise)
    found[:] = [extra, *P]                            # the edit's search also finds the archive passage
    body = c.post("/api/chat/", json={"query": "add the archive step", "document_id": doc_id, "session_id": sid, "mode": "auto"}, headers=h).text
    assert [p["chunk_id"] for p in seen["passages"]][: len(first)] == [s["chunk_id"] for s in first]
    assert seen["passages"][-1]["chunk_id"] == 2 and '"id": "b3"' in seen["task"] and "add the archive step" in seen["task"]
    assert json.loads(body.split("⟦visual ", 1)[1].split("⟧", 1)[0])["revised"] is True


def test_a_diagram_from_a_less_careful_model_is_still_drawn(monkeypatch):
    # fallback models sometimes leave out ids and link sentences: boxes get ids, unverified links aren't drawn
    scene = visual.Scene.model_validate({"title": "Claims", "groups": [
        {"title": "Customer", "boxes": [{"title": "Claim form", "cites": [1]}, {"title": "Deadline", "cites": [1]}]},
        {"title": "Insurer", "boxes": [{"title": "Review", "cites": [1]}]}],
        "links": [{"from": "x", "to": "y", "label": "sends", "cites": [1]}]})
    monkeypatch.setattr(structured, "generate", _gen(scene))
    v = visual.build("draw the claims architecture", P)
    assert v["layout"] == "layers" and sum(len(g["boxes"]) for g in v["groups"]) == 3 and v["links"] == []
    assert len({b["id"] for g in v["groups"] for b in g["boxes"]}) == 3
