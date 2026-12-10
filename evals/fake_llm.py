"""
A stand-in for the language model that answers every prompt with well-formed, plausible JSON, so each eval can be
run from start to finish, report included, without spending any quota (evals/queue.py smoke). Its scores mean
nothing; a crash does: two evals once ran for hours on real models before failing on their last line.
"""

from __future__ import annotations

import json
import re
from typing import Any

QUOTE = "Northwind Analytics closed the third quarter of 2026"


def _quote(prompt: str) -> str:
    """A verbatim run of words from the first passage in the prompt (checkers look quotes up in the passages)."""
    m = re.search(r"<<<PASSAGE[^\n]*>>>\n(.*?)\n<<<END", prompt, re.S) or re.search(r"(?:PASSAGE|Passage|Pins)[^\n]*:\n(.*)", prompt, re.S)
    words = (m.group(1) if m else QUOTE).split()
    return " ".join(words[:12]) or QUOTE


def _instance(node: Any, root: dict, quote: str, name: str = "", k: int = 1, depth: int = 0) -> Any:
    if not isinstance(node, dict) or depth > 8:
        return None
    if "$ref" in node:
        return _instance(root.get("$defs", {}).get(node["$ref"].rsplit("/", 1)[-1], {}), root, quote, name, k, depth + 1)
    if "const" in node:
        return node["const"]
    if "enum" in node:
        return node["enum"][0]
    for union in ("anyOf", "oneOf"):
        if union in node:
            options = [o for o in node[union] if o.get("type") != "null"]
            return _instance(options[0], root, quote, name, k, depth + 1) if options else None
    kind = node.get("type")
    if kind == "object" or "properties" in node:
        return {p: _instance(v, root, quote, p, k, depth + 1) for p, v in node.get("properties", {}).items() if p != "support"}
    if kind == "array":
        if name in ("cites", "citations"):
            return [1]
        if name == "options":
            return [f"{quote} {i}" for i in range(1, 5)]         # a quiz question needs four different ones
        n = max(2, min(node.get("minItems", 2), 8))
        return [_instance(node.get("items", {}), root, quote, "", i, depth + 1) for i in range(1, n + 1)]
    if kind == "integer":
        return k
    if kind == "number":
        return float(k)
    if kind == "boolean":
        return True
    if name in ("source", "target"):
        return f"Concept {1 if name == 'source' else 2}"
    if name in ("name", "id"):
        return f"Concept {k}"
    if name in ("due", "who", "due_date"):
        return ""
    return f"{quote} {k}" if name in ("title", "heading", "label", "topic", "question") else quote


def reply(messages: list[dict]) -> str:
    prompt = "\n".join(str(m.get("content", "")) for m in messages)
    quote = _quote(prompt)
    m = re.search(r"JSON schema:\n(\{.*?\})\n\n", prompt, re.S)
    if m:
        try:
            schema = json.loads(m.group(1))
        except ValueError:                       # long schemas are cut in the prompt
            return "{}"
        return json.dumps(_instance(schema, schema, quote))
    results = [{"id": i, "supported": "yes", "evidence": quote, "label": "yes", "why": "x", "contradiction": i % 2 == 0, "same_situation": True,
                "a_about": "x", "b_about": "x", "material": i % 2 == 0, "explanation": f"Explanation {i}."} for i in range(1, 41)]
    return json.dumps({"results": results, "label": "yes", "correct": "yes", "abstained": False, "answer": quote,
                       "questions": ["What was revenue?", "What was margin?"], "html": f"<main><h1>{quote}</h1></main>"})
