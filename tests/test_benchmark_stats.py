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


PASSAGES = (
    "Third-party data or systems can accelerate research and development and facilitate technology "
    "transition. They also may complicate risk measurement."
)


def _verify(quote, label="yes"):
    from evals.benchmark.answers import verify_claims

    return verify_claims([{"text": "c", "supported": label, "evidence": quote}], PASSAGES)[0]


def test_real_quote_with_unicode_hyphen_is_accepted():
    assert _verify("Third\u2011party data or systems can accelerate research and development")["supported"] == "yes"


def test_shortened_and_joined_quotes_are_accepted():
    assert _verify("Third-party data or systems can accelerate ... They also may complicate risk measurement.")["evidence_verified"]
    assert _verify("can accelerate research and development | They also may complicate risk measurement")["evidence_verified"]


def test_invented_quote_downgrades_the_claim():
    c = _verify("Third-party data always introduces legal liability for the deployer", "partial")
    assert c["supported"] == "no" and c["supported_raw"] == "partial"


def test_missing_quote_downgrades_the_claim():
    assert _verify("")["supported"] == "no"


def test_not_in_document_statements_are_not_scored_as_claims():
    from services.claim_check import verify_claims

    c = verify_claims([{"text": "The document does not name the CEO", "supported": "n/a", "evidence": ""}], PASSAGES)[0]
    assert c["supported"] == "n/a" and "supported_raw" not in c


@pytest.mark.parametrize("passage,quote", [
    # a word the PDF broke across lines, read back as one word
    ("whose primary function is the presenta- tion of formal instruction and that has a regu-\nlar faculty",
     "primary function is the presentation of formal instruction and that has a regular faculty"),
    # a list number in the middle of the sentence
    ("if you: 1. Attend a primary or secondary school; or 2. Attend an educational institution that: a. Provides a program",
     "Attend a primary or secondary school; or Attend an educational institution that..."),
    # two bullets quoted together
    ("• If you see someone suspicious, report it. • Run, hide, or fight. • Take a training course to learn first aid",
     "If you see someone suspicious, report it. • Take a training course to learn first aid"),
    ("Net sales | 12 | 34 | 56 |", "12 | 34 | 56"),
])
def test_a_true_quote_passes_whatever_pdf_extraction_did_to_the_page(passage, quote):
    from services.claim_check import verify_claims

    assert verify_claims([{"supported": "yes", "evidence": quote}], passage)[0]["supported"] == "yes"


@pytest.mark.parametrize("quote", [
    "The contracting officer may not offer Government financing in accordance with the policies and procedures in part 32",
    "The contracting officer may offer Government financing in accordance with the policies and procedures in part 35",
    "The finance director may offer Government financing in accordance with the policies and procedures in part 32",
])
def test_a_quote_with_a_changed_word_number_or_not_fails(quote):
    from services.claim_check import verify_claims

    passage = "The contracting officer may offer Government financing in accordance with the policies and procedures in part 32."
    assert verify_claims([{"supported": "yes", "evidence": quote}], passage)[0]["supported"] == "no"
