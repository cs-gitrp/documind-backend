"""Replies that lost a brace between list items are read, instead of throwing a whole answer away."""

import pytest

from services.claim_check import parse_json_object

GOOD = {"summary": [{"text": "Revenue rose.", "cites": [1]}, {"text": "Margin too.", "cites": [2]}], "questions": ["Why?"]}


@pytest.mark.parametrize("raw", [
    '{"summary":[{"text":"Revenue rose.","cites":[1]},{"text":"Margin too.","cites":[2]}],"questions":["Why?"]}',
    '{"summary":[{"text":"Revenue rose.","cites":[1]},"text":"Margin too.","cites":[2]}],"questions":["Why?"]}',
    '{"summary":[{"text":"Revenue rose.","cites":[1]},"{"text":"Margin too.","cites":[2]}],"questions":["Why?"]}',
    '{"summary":[{"text":"Revenue rose.","cites":[1]},"{text":"Margin too.","cites":[2]}],"questions":["Why?"]}',
    '{"summary":[{"text":"Revenue rose.","cites":[1]},"{\\"text\\":\\"Margin too.\\",\\"cites\\":[2]}],"questions":["Why?"]}',
    '```json\n{"summary":[{"text":"Revenue rose.","cites":[1]}, {"text":"Margin too.","cites":[2]}"],"questions":["Why?"]}}\n```',
])
def test_a_lost_brace_is_put_back(raw):
    assert parse_json_object(raw) == GOOD


@pytest.mark.parametrize("raw", ["", "no json here", '{"rows":[{"text":"cut off half w', '{"rows":[{"a":1},{"b":', '{"questions":[why, how]}'])
def test_what_cannot_be_read_stays_unread(raw):
    assert parse_json_object(raw) is None


def test_text_that_only_looks_broken_is_untouched():
    raw = '{"items":[{"text":"write }, \\"text\\": and {\\"a\\"} here"},{"text":"b"}]}'
    assert parse_json_object(raw) == {"items": [{"text": 'write }, "text": and {"a"} here'}, {"text": "b"}]}
