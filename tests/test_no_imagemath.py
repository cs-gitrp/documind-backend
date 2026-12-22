"""The security audit skips GHSA-rr9w-vmjp-9cg9 (a Pillow flaw with no fix yet) only because PIL.ImageMath is never used.
If this fails, stop using ImageMath or upgrade Pillow and drop the skip in .github/workflows/security.yml."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_nothing_uses_pil_imagemath():
    skip = {"venv", ".venv", "node_modules", ".git", "__pycache__"}
    users = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*.py")
             if not skip & set(p.parts) and p.name != "test_no_imagemath.py" and "ImageMath" in p.read_text(encoding="utf-8", errors="ignore")]
    assert users == []
