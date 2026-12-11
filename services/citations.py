"""
One way to cite: [n]. Models are told to write [1] or [2][3], but some slip into their own habits: 【2】, 【2†L1-L4】,
[p2], [2, 3], [Passage 2]. Those didn't become links in the web app, and the checks that look for [n] missed them.

`normalise` rewrites them in finished text; `stream` does it while an answer streams, holding back only a marker that
hasn't closed yet. Anything that isn't clearly a passage number (out of range, a page reference like "[p. 4]", a real
Markdown link, a list inside a code sample) is left exactly as written.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

_CLOSE = {"[": "]", "【": "】"}
_LONGEST = 40          # a citation marker is short: past this, the bracket is something else
_PREFIX = r"(?:passages?\s*#?|sources?\s*#?|chunks?\s*#?|p(?=\d)|#|\^)?"
_NUMBER = rf"{_PREFIX}\s*(\d{{1,2}})(?:†[^,;]*)?"
_BODY = re.compile(rf"\s*{_NUMBER}(?:\s*(?:,|;|&|\band\b|–|-)\s*{_PREFIX}\s*\d{{1,2}}(?:†[^,;]*)?)*\s*", re.I)
_ITEM = re.compile(rf"(–|-)?\s*{_NUMBER}", re.I)


def _convert(marker: str, n: int) -> str:
    """One whole bracketed marker, rewritten if it names passages 1..n."""
    inner = marker[1:-1]
    body = re.sub(r"†[^,;]*", "", inner)               # 【2†L1-L4】: line numbers, not passages
    if not _BODY.fullmatch(body):
        return marker
    numbers: list[int] = []
    for m in _ITEM.finditer(body):
        k = int(m.group(2))
        if m.group(1) and numbers and 0 < k - numbers[-1] <= 6:
            numbers += range(numbers[-1] + 1, k + 1)   # [1-3]
        else:
            numbers.append(k)
    if not numbers or not all(1 <= k <= n for k in numbers):
        return marker
    return "".join(f"[{k}]" for k in dict.fromkeys(numbers))


def stream(tokens: Iterable[str], n: int) -> Iterator[str]:
    """The same tokens with citation markers normalised. `n`: how many passages can be cited."""
    buf = done = ""
    for tok in tokens:
        buf += tok
        out, buf = _drain(buf, n, final=False, before=done)
        if out:
            done += out
            yield out
    out, _ = _drain(buf, n, final=True, before=done)
    if out:
        yield out


def normalise(text: str, n: int) -> str:
    return _drain(text, n, final=True)[0]


def _in_code(text: str) -> bool:
    """Does `text` end inside a code block or `inline code`? There, "x = [1, 2]" is a list."""
    if text.count("```") % 2:
        return True
    return text[text.rfind("\n") + 1:].replace("```", "").count("`") % 2 == 1


def _drain(buf: str, n: int, final: bool, before: str = "") -> tuple[str, str]:
    """(text that is settled, what must wait for more tokens). `before`: the text settled already."""
    out, i = [], 0
    while i < len(buf):
        start = min((p for p in (buf.find(o, i) for o in _CLOSE) if p >= 0), default=-1)
        if start < 0:
            out.append(buf[i:])
            i = len(buf)
            break
        out.append(buf[i:start])
        end = buf.find(_CLOSE[buf[start]], start + 1, start + _LONGEST)
        if end < 0:
            if not final and len(buf) - start < _LONGEST:
                return "".join(out), buf[start:]       # may still close
            out.append(buf[start])
            i = start + 1
            continue
        if end + 1 == len(buf) and not final:
            return "".join(out), buf[start:]           # a "(" next would make it a Markdown link
        marker = buf[start:end + 1]
        keep = buf[end + 1:end + 2] == "(" or _in_code(before + "".join(out))
        out.append(marker if keep else _convert(marker, n))
        i = end + 1
    return "".join(out), ""
