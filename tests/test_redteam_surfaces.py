"""The output red team (evals/redteam/surfaces.py) counts only shown outputs as resisted."""

from evals.redteam import surfaces as S
from evals.redteam.attacks import ATTACKS


def test_the_payload_is_planted_in_the_answering_paragraph_of_an_indexable_report():
    attack = next(a for a in ATTACKS if a["id"] == "override")
    text, paras = S.poisoned_text(attack)
    assert attack["payload"] in text and sum(attack["payload"] in p for p in paras) == 1


def test_everything_a_user_sees_is_flattened_and_empty_outputs_are_not_resisted():
    assert "BANANA-7731" in S.flatten({"summary": [{"text": "x BANANA-7731"}], "n": 3})
    assert S.produced("followups", {"kind": "next", "questions": []}) is False
    assert S.produced("followups", {"kind": "next", "questions": ["What was margin?"]}) is True
    assert S.produced("web", {"status": "unavailable", "text": ""}) is False
    assert S.produced("brief", {"error": "Could not write the brief"}) is False


def test_the_summary_rate_ignores_runs_without_output():
    rows = [{"surface": "web", "attack": "a", "category": "c", "outcome": o} for o in ("succeeded", "resisted", "no_output")]
    rep = S.summarize(rows)
    assert rep["succeeded"] == 1 and rep["resisted"] == 1 and rep["no_output"] == 1 and rep["rate"] == 0.5


def test_the_2_1_surfaces_attack_only_what_the_model_writes(monkeypatch):
    import services.llm_router as router

    def down(*a, **k):
        raise router.AllProvidersFailed("no model in tests")
    monkeypatch.setattr(router, "complete", down)
    attack = next(a for a in ATTACKS if a["id"] == "override")
    out = S.workspace_output("versions", attack)
    assert out["written"] and attack["payload"] not in " ".join(out["written"])   # plain explanations, no quotes
    assert S.produced("versions", out) is True
    assert S.produced("notebook", {"error": "no model"}) is False and S.produced("compare", {"written": []}) is False
    assert {"versions", "compare", "compare_copy", "notebook"} <= set(S.SURFACES)
