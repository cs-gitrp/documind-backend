"""Benchmark helpers: evidence matching and the paired bootstrap behind the published CIs."""

import pytest

from evals.benchmark.corpus_utils import contains_evidence, normalize, paired_bootstrap


def test_identical_samples_have_a_zero_width_interval():
    r = paired_bootstrap([1, 0, 1, 1], [1, 0, 1, 1])
    assert r["mean"] == r["lo"] == r["hi"] == 0 and not r["significant"]


def test_consistent_improvement_is_significant_and_deterministic():
    a = [1] * 40 + [0] * 8
    b = [0] * 20 + [1] * 20 + [0] * 8
    first, second = paired_bootstrap(a, b), paired_bootstrap(a, b)
    assert first == second                      # seeded, so reruns publish the same CI
    assert first["significant"] and first["lo"] > 0


def test_noisy_difference_is_not_significant():
    a = [1, 0] * 24
    b = [0, 1] * 24
    assert not paired_bootstrap(a, b)["significant"]


def test_unpaired_samples_are_rejected():
    with pytest.raises(ValueError):
        paired_bootstrap([1, 0], [1])


def test_evidence_matching_survives_pdf_line_breaks_and_quotes():
    chunk = "The organization’s risk tol-\nerance is defined   by leadership."
    assert normalize("risk tolerance") in normalize(chunk)
    assert contains_evidence(chunk, "organization's risk tolerance is defined by leadership")
    assert not contains_evidence(chunk, "an entirely different sentence about suppliers")
