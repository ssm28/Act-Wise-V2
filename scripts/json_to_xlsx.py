"""
json_to_xlsx.py — Export extracted section JSON to Excel for exception review.

Includes Chapter and pre-fills the Flag column from the extractor so you can
review only anomalies (use --flagged-only to export just flagged rows).

Usage:
    python scripts/json_to_xlsx.py data/processed/bns_2023.json data/review/bns_review.xlsx
    python scripts/json_to_xlsx.py data/processed/bns_2023.json data/review/bns_flagged.xlsx --flagged-only
"""

import argparse
import json
import sys
from openpyxl import Workbook
from openpyxl.styles import Font


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_json")
    parser.add_argument("output_xlsx")
    parser.add_argument("--flagged-only", action="store_true",
                        help="Export only rows with non-empty Flag or missing Chapter.")
    args = parser.parse_args()

    with open(args.input_json, encoding="utf-8") as f:
        records = json.load(f)

    if args.flagged_only:
        records = [r for r in records if r.get("flag") or not r.get("chapter")]

    wb = Workbook()
    ws = wb.active
    ws.title = "Sections"

    headers = ["Act", "Chapter", "Section", "Text", "Flag", "Reviewed"]
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True)

    for rec in records:
        ws.append([
            rec.get("act", ""),
            rec.get("chapter", ""),
            rec.get("section", ""),
            rec.get("text", ""),
            rec.get("flag", ""),
            "",
        ])

    widths = {"A": 26, "B": 28, "C": 10, "D": 100, "E": 28, "F": 10}
    for col, width in widths.items():
        ws.column_dimensions[col].width = width

    for row in ws.iter_rows(min_row=2):
        row[3].alignment = row[3].alignment.copy(wrap_text=True)

    ws.freeze_panes = "A2"
    wb.save(args.output_xlsx)
    print(f"Wrote {len(records)} rows to {args.output_xlsx}", file=sys.stderr)


if __name__ == "__main__":
    main()
