"""
validate_json.py — Automated QA check for extracted statute JSON files.

Replaces having to read hundreds of clean spreadsheet rows manually by
pinpointing only structural errors, sequence gaps, fused words, and
length anomalies.

Usage:
    python scripts/validate_json.py data/processed/bns_2023.json
    python scripts/validate_json.py --all
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config

LONG_GLUED_RE = re.compile(r"\b[a-z]{16,}\b|\b[a-z]+[A-Z][a-z]+\b")


def validate_file(json_path: Path) -> int:
    """Validate one JSON file. Returns number of hard errors."""
    records = json.loads(json_path.read_text(encoding="utf-8"))
    print(f"\n=== QA Report: {json_path.name} ({len(records)} records) ===")

    empty_sec = [i for i, r in enumerate(records) if not str(r.get("section", "")).strip()]
    empty_txt = [i for i, r in enumerate(records) if not str(r.get("text", "")).strip()]
    empty_ch = sum(1 for r in records if not str(r.get("chapter", "")).strip())

    secs = [str(r.get("section", "")).strip() for r in records if str(r.get("section", "")).strip()]
    dupes = [k for k, v in Counter(secs).items() if v > 1]

    # Check missing integer numbers between 1 and max integer section
    base_nums = sorted({
        int(m.group(1))
        for s in secs
        if (m := re.match(r"^(\d+)[A-Z]?$", s))
    })
    missing_nums = []
    if base_nums:
        expected = set(range(1, max(base_nums) + 1))
        missing_nums = sorted(expected - set(base_nums))

    flagged = [(r.get("section"), r.get("flag")) for r in records if r.get("flag")]
    short_recs = [(r.get("section"), len(r.get("text", ""))) for r in records if len(r.get("text", "").strip()) < 40]
    long_recs = [(r.get("section"), len(r.get("text", ""))) for r in records if len(r.get("text", "")) > 1500]

    glued_hits = []
    for r in records:
        hits = LONG_GLUED_RE.findall(r.get("text", ""))
        # Filter out legitimate long English/legal words
        legit = {
            "imprisonment", "constitution", "constitutional", "representations",
            "representation", "acknowledgement", "acknowledgment", "notwithstanding",
            "telecommunications", "responsibilities", "responsibility",
            "counterfeiting", "administration", "recommendations", "recommendation",
            "identification", "disqualification", "discrimination", "misappropriation",
            "extraterritorial", "unconstitutional", "authorisations", "authorisation",
            "classifications", "classification", "establishments", "establishment",
            "infrastructure", "communications", "communication", "implementation",
            "interpretation", "representative", "representatives", "qualifications",
            "circumstances", "circumstance", "considerations", "consideration",
            "electromagnetic", "correspondence", "apprenticeship", "pharmaceutical",
            "unparliamentary", "retrospectively", "proportionately",
            "telecommunication", "disqualifications", "administratively",
            "disproportionate", "plenipotentiaries",
        }
        suspect = [h for h in hits if h.lower() not in legit]
        if suspect:
            glued_hits.append((r.get("section"), suspect[:5]))

    print(f"  Empty section IDs   : {len(empty_sec)}")
    print(f"  Empty text records  : {len(empty_txt)}")
    print(f"  Duplicate sections  : {dupes[:15]} (total {len(dupes)})")
    print(f"  Missing chapter tags: {empty_ch}/{len(records)}")
    print(f"  Missing integer #s  : {missing_nums[:25]} (total {len(missing_nums)})")
    print(f"  Extractor flags     : {len(flagged)}")
    for sec, flg in flagged[:10]:
        print(f"    - Sec {sec}: {flg}")
    print(f"  Short (<40 chars)   : {short_recs[:10]}")
    print(f"  Long (>1500 chars)  : {len(long_recs)} (will be clause-chunked at embed time)")
    print(f"  Suspect glued words : {len(glued_hits)} sections")
    for sec, words in glued_hits[:10]:
        print(f"    - Sec {sec}: {words}")

    return len(empty_sec) + len(empty_txt) + len(dupes)


def main():
    parser = argparse.ArgumentParser(description="QA-check extracted statute JSON files.")
    parser.add_argument("json_path", nargs="?", help="Path to a single JSON file.")
    parser.add_argument("--all", action="store_true", help="Validate all JSONs in data/processed/.")
    args = parser.parse_args()

    if args.all:
        paths = sorted(config.PROCESSED_DATA_DIR.glob("*.json"))
    elif args.json_path:
        paths = [Path(args.json_path)]
    else:
        parser.error("Provide a json_path or --all")

    total_errors = sum(validate_file(p) for p in paths)
    sys.exit(1 if total_errors else 0)


if __name__ == "__main__":
    main()
