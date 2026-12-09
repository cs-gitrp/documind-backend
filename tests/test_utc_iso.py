"""API times are ISO 8601 UTC with one "Z", whether the row was just created (aware) or read back (naive)."""

import datetime
from datetime import timezone

from models.database import utc_iso


def test_aware_and_naive_times_both_get_a_single_z():
    naive = datetime.datetime(2026, 12, 9, 5, 1, 19)
    aware = datetime.datetime(2026, 12, 9, 10, 31, 19, tzinfo=timezone(datetime.timedelta(hours=5, minutes=30)))
    assert utc_iso(naive) == "2026-12-09T05:01:19Z"
    assert utc_iso(aware) == "2026-12-09T05:01:19Z"                  # converted to UTC, no "+05:30Z" / "+00:00Z"
    assert utc_iso(datetime.datetime.now(timezone.utc)).count("Z") == 1 and "+" not in utc_iso(datetime.datetime.now(timezone.utc))
    assert utc_iso(None) is None
