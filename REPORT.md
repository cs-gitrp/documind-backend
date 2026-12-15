# Eval report

| Measured | Result | 95% interval | Models that wrote the output | Date | Code |
|---|---|---|---|---|---|
| Contradiction finder: findings we did not plant (false alarms, or real ones in the source) | 0 in 4 documents | | see the result file | 2026-12-11 | ccbca70 |
| Contradiction finder: planted contradicting statements found | 25 of 36 (69%) | 53% to 82% | see the result file | 2026-12-11 | ccbca70 |
| Contradiction finder: findings we did not plant (false alarms, or real ones in the source) (unseen documents) | 3 in 6 documents | | see the result file | 2026-12-11 | ccbca70 |
| Contradiction finder: planted contradicting statements found (unseen documents) | 39 of 56 (70%) | 57% to 80% | see the result file | 2026-12-11 | ccbca70 |
| Action list: expected items found | 18 of 20 (90%) | 70% to 97% | gemini-3.5-flash-lite, gpt-oss-20b | 2026-12-11 | 6101e2f |
| Action list: dates right | 10 of 11 (91%) | 62% to 98% | gemini-3.5-flash-lite, gpt-oss-20b | 2026-12-11 | 6101e2f |
| Action list: items backed by the document | 29 of 29 (100%) | 88% to 100% | gemini-3.5-flash-lite, gpt-oss-20b | 2026-12-11 | 6101e2f |
| Templates: expected facts found | 47 of 49 (96%) | 86% to 99% | gemini-3.5-flash-lite, gpt-oss-20b | 2026-12-11 | 6101e2f |
| Templates: items backed by the document | 78 of 79 (99%) | 93% to 100% | gemini-3.5-flash-lite, gpt-oss-20b | 2026-12-11 | 6101e2f |
| Templates: empty sections left empty | 11 of 11 (100%) | 74% to 100% | gemini-3.5-flash-lite, gpt-oss-20b | 2026-12-11 | 6101e2f |
| Generated pages: built | 6 of 6 (100%) | 61% to 100% | see the result file | 2026-12-11 | 6101e2f |
| Generated pages: statements backed by the document | 40 of 43 (93%) | 81% to 98% | see the result file | 2026-12-11 | 6101e2f |
| Diagrams: built | 8 of 14 (57%) | 33% to 79% | see the result file | 2026-12-11 | 6101e2f |
| Diagrams: statements backed by the document | 43 of 43 (100%) | 92% to 100% | see the result file | 2026-12-11 | 6101e2f |
| Compare (two versions): planted differences found | 17 of 17 (100%) | 82% to 100% | gpt-oss-20b | 2026-12-11 | 6101e2f |
| Compare (two versions): rows that are real differences | 17 of 17 (100%) | 82% to 100% | gpt-oss-20b | 2026-12-11 | 6101e2f |
| Compare (two versions, as if unrelated): planted differences found | 17 of 17 (100%) | 82% to 100% | gemini-3.5-flash-lite | 2026-12-15 | 3c11b27 |
| Compare (two versions, as if unrelated): rows that are real differences | 17 of 17 (100%) | 82% to 100% | gemini-3.5-flash-lite | 2026-12-15 | 3c11b27 |
| Compare (different documents): differences found | 14 of 14 (100%) | 78% to 100% | gemini-3.5-flash-lite, gpt-oss-120b, gpt-oss-20b | 2026-12-15 | 3c11b27 |
| Compare (different documents): rows that are real differences | 14 of 14 (100%) | 78% to 100% | gemini-3.5-flash-lite, gpt-oss-120b, gpt-oss-20b | 2026-12-15 | 3c11b27 |
| Compare (different documents, long): differences found | 35 of 39 (90%) | 76% to 96% | gemini-3.5-flash-lite, gpt-oss-120b, gpt-oss-20b | 2026-12-15 | 3c11b27 |
| Compare (different documents, long): rows that are real differences | 37 of 37 (100%) | 91% to 100% | gemini-3.5-flash-lite, gpt-oss-120b, gpt-oss-20b | 2026-12-15 | 3c11b27 |
| Compare (different documents, held out): differences found | 28 of 28 (100%) | 88% to 100% | gemini-3.5-flash-lite, gpt-oss-120b, gpt-oss-20b | 2026-12-15 | 3c11b27 |
| Compare (different documents, held out): rows that are real differences | 28 of 28 (100%) | 88% to 100% | gemini-3.5-flash-lite, gpt-oss-120b, gpt-oss-20b | 2026-12-15 | 3c11b27 |
| Compare (different documents, long, held out): differences found | 24 of 28 (86%) | 69% to 94% | gemini-3.5-flash-lite, gpt-oss-120b, gpt-oss-20b | 2026-12-15 | 3c11b27 |
| Compare (different documents, long, held out): rows that are real differences | 23 of 23 (100%) | 86% to 100% | gemini-3.5-flash-lite, gpt-oss-120b, gpt-oss-20b | 2026-12-15 | 3c11b27 |
| Notebook report: sentences backed by the pins | 30 of 30 (100%) | 89% to 100% | gemini-3.5-flash-lite, gpt-oss-20b | 2026-12-11 | 6101e2f |
| Concept maps: statements backed by the document | 90 of 94 (96%) | 90% to 98% | see the result file | 2026-12-12 | 8d14222 |
| Study mode: quiz answers backed by the document | 22 of 23 (96%) | 79% to 99% | see the result file | 2026-12-13 | 8d14222 |
| Study mode: flashcards backed by the document | 34 of 34 (100%) | 90% to 100% | see the result file | 2026-12-13 | 8d14222 |

Statements are judged by gpt-oss-120b ("yes" or "partial" counts as backed). Not listed: evals still to run.
