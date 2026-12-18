"""Every table a service defines is created at startup by init_db, never as a side effect of some import order."""

from pathlib import Path

from models.database import TABLE_MODULES

ROOT = Path(__file__).resolve().parents[1]


def test_every_service_that_defines_a_table_is_created_at_startup():
    defining = {
        ".".join(p.relative_to(ROOT).with_suffix("").parts)
        for p in (ROOT / "services").rglob("*.py")
        if "__tablename__" in p.read_text(encoding="utf-8")
    }
    assert defining <= set(TABLE_MODULES), f"add to TABLE_MODULES: {sorted(defining - set(TABLE_MODULES))}"
