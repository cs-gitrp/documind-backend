"""One way to cite, however the model wrote it: [n]."""

import pytest

from services import citations


@pytest.mark.parametrize("wrote,shown", [
    ("Due on the 5th【2】.", "Due on the 5th[2]."), ("a【3†L1-L4】", "a[3]"), ("Deposit £1,670 [p2]", "Deposit £1,670 [2]"),
    ("both [2, 3]", "both [2][3]"), ("all [1-3]", "all [1][2][3]"), ("[Passage 2] [source 3]", "[2] [3]"), ("【1, 2】", "[1][2]"),
])
def test_other_ways_of_citing_become_ours(wrote, shown):
    assert citations.normalise(wrote, 5) == shown
    assert "".join(citations.stream(list(wrote), 5)) == shown                   # the same when it arrives letter by letter


@pytest.mark.parametrize("text", ["[p. 4]", "[12]", "[x] done", "[2](http://a.b)", "list[0]", "in [2024]", "[p9]", "open [p", "【note】", "[2][3]",
                                  "```python\nx = [1, 2]\n```", "use `[1, 2]` here", "```\na\n```\n`[2, 3]`"])
def test_anything_else_is_left_alone(text):
    assert citations.normalise(text, 5) == text and "".join(citations.stream(list(text), 5)) == text


def test_citations_after_a_code_sample_still_become_ours():
    for wrote, shown in [("```\nx = [1, 2]\n```\nSee [p2].", "```\nx = [1, 2]\n```\nSee [2]."), ("`a[1, 2]` is a list [1, 2]", "`a[1, 2]` is a list [1][2]")]:
        assert citations.normalise(wrote, 5) == shown and "".join(citations.stream(list(wrote), 5)) == shown


def test_a_marker_is_held_back_only_until_it_closes():
    assert list(citations.stream(["The rent ", "[", "p2", "] is", " due"], 3)) == ["The rent ", "[2] is", " due"]
