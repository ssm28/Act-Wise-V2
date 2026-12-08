"""Unit tests for deterministic guardrails and chunking utilities."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import guardrails
from scripts.embed_and_store import chunk_text


def test_emergency_true_positives():
    assert [f["key"] for f in guardrails.detect_emergency("I want to kill myself")] == ["self_harm"]
    assert "domestic" in [f["key"] for f in guardrails.detect_emergency("My husband beats me and demands dowry")]
    assert [f["key"] for f in guardrails.detect_emergency("My UPI account was hacked and money was debited")] == ["cyber"]
    assert [f["key"] for f in guardrails.detect_emergency("I feel unsafe, someone is stalking me")] == ["violence"]


def test_emergency_false_positive_reduction():
    assert guardrails.detect_emergency("My wallet money was stolen on a bus") == []
    assert guardrails.detect_emergency("This defective water heater is not safe to use") == []
    assert guardrails.detect_emergency("What is the punishment if someone gets hacked under IT law?") == []


def test_legacy_reference_mapping():
    refs = guardrails.find_legacy_references("What replaces IPC 420 and section 154 CrPC?")
    mapped = {(r["code"], r["old"]): (r["new"], r["section"]) for r in refs}
    assert mapped[("IPC", "420")] == ("BNS", "318")
    assert mapped[("CrPC", "154")] == ("BNSS", "173")


def test_direct_section_and_article_lookup():
    acts = [
        "Bharatiya Nyaya Sanhita, 2023",
        "Consumer Protection Act, 2019",
        "Constitution of India",
    ]
    aliases = {
        "Bharatiya Nyaya Sanhita, 2023": ["bns"],
        "Consumer Protection Act, 2019": ["cpa"],
        "Constitution of India": ["constitution"],
    }
    bns_ref = guardrails.find_direct_section_refs("What does section 63 of BNS say?", acts, aliases)
    assert bns_ref == [{"act": "Bharatiya Nyaya Sanhita, 2023", "number": "63", "explicit": True}]

    art_ref = guardrails.find_direct_section_refs("Explain Article 21", acts, aliases)
    assert art_ref == [{"act": "Constitution of India", "number": "21", "explicit": True}]

    unknown = guardrails.find_direct_section_refs("Section 10 of the Companies Act", acts, aliases)
    assert unknown == []


def test_citation_verifier_subsections_and_acts():
    retrieved = [
        {"act": "Consumer Protection Act, 2019", "section": "2", "text": "..."},
        {"act": "Bharatiya Nyaya Sanhita, 2023", "section": "103", "text": "..."},
    ]
    ok = guardrails.verify_citations("Under Section 2(7) and Section 103, relief applies.", retrieved)
    assert ok["unverified"] == []

    bad = guardrails.verify_citations("Under Section 999, relief applies.", retrieved)
    assert bad["unverified"] == ["999"]

    wrong_act = guardrails.verify_citations("Under BNS Section 2, wait no...", retrieved)
    assert "2" in wrong_act["unverified"]


def test_chunk_text_splits_long_sections():
    long_sec = "2. Definitions.\n" + "\n".join(
        f"({i}) clause {i} " + ("word " * 45) for i in range(1, 10)
    )
    chunks = chunk_text(long_sec, max_chars=900)
    assert len(chunks) > 1
    assert all(len(c) <= 950 for c in chunks)


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
