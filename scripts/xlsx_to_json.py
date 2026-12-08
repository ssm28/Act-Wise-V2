"""
xlsx_to_json.py — Turn reviewed Excel rows back into clean statute JSON.

Supports merging exception-only edits back into a full JSON file via
--base-json, or converting a full spreadsheet directly.

Usage:
    python scripts/xlsx_to_json.py data/review/bns_review.xlsx data/processed/bns_2023.json
    python scripts/xlsx_to_json.py data/review/bns_flagged.xlsx data/processed/bns_2023.json --base-json data/processed/bns_2023.json
"""

import argparse
import json
import sys
from openpyxl import load_workbook


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_xlsx")
    parser.add_argument("output_json")
    parser.add_argument("--base-json", default=None,
                        help="Optional full JSON to patch with edited rows by (Act, Section).")
    args = parser.parse_args()

    wb = load_workbook(args.input_xlsx, data_only=True)
    ws = wb.active

    header_row = [c.value for c in ws[1]]
    col_idx = {name: i for i, name in enumerate(header_row) if name}

    for required in ("Act", "Section", "Text"):
        if required not in col_idx:
            sys.exit(f"Missing required column: {required}")

    chapter_idx = col_idx.get("Chapter")
    flag_idx = col_idx.get("Flag")

    reviewed_records = []
    deleted_keys = set()
    skipped = 0

    for row in ws.iter_rows(min_row=2, values_only=True):
        act = str(row[col_idx["Act"]] or "").strip()
        chapter = str(row[chapter_idx] or "").strip() if chapter_idx is not None else ""
        section = str(row[col_idx["Section"]] or "").strip()
        text = row[col_idx["Text"]]
        flag = row[flag_idx] if flag_idx is not None else None

        if flag and str(flag).strip().lower() in ("delete", "skip"):
            deleted_keys.add((act, section))
            skipped += 1
            continue
        if not text or not str(text).strip():
            print(f"WARNING: empty text for section {section!r}, skipping.", file=sys.stderr)
            skipped += 1
            continue

        reviewed_records.append({
            "act": act,
            "chapter": chapter,
            "section": section,
            "text": str(text).strip(),
        })

    if args.base_json:
        with open(args.base_json, "r", encoding="utf-8") as f:
            base = json.load(f)
        patch_map = {(r["act"], r["section"]): r for r in reviewed_records}
        merged = []
        for r in base:
            key = (str(r.get("act", "")).strip(), str(r.get("section", "")).strip())
            if key in deleted_keys:
                continue
            merged.append(patch_map.pop(key, {
                "act": key[0],
                "chapter": str(r.get("chapter", "")).strip(),
                "section": key[1],
                "text": str(r.get("text", "")).strip(),
            }))
        merged.extend(patch_map.values())
        final_records = merged
    else:
        final_records = reviewed_records

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(final_records, f, ensure_ascii=False, indent=2)

    print(f"Wrote {len(final_records)} records ({skipped} skipped) to {args.output_json}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
