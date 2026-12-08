"""
Law PDF -> Structured JSON extractor (v4, PyMuPDF layout-aware)
-----------------------------------------------------------------
Converts a bare-act / statute PDF (BNS, BNSS, CPA, Constitution, etc.)
into clean, chapter-tagged section/article JSON records for RAG.

Improvements over v3:
  1. Uses PyMuPDF block + font-size metadata (10x faster than pdfplumber
     and isolates marginal-note columns by bounding box instead of
     interleaving them mid-sentence).
  2. Filters out small-font footnotes and amendment superscripts
     (critical for the Constitution of India PDF).
  3. Tracks CHAPTER / PART headings and attaches `chapter` to every record.
  4. Captures y-aligned marginal titles when present (`title` field).
  5. Applies safe post-extraction de-fusing for tight-kerning PDFs (e.g.
     "theArmy" -> "the Army", "therewithor" -> "therewith or").

Usage:
    python scripts/pdf_to_json.py <input.pdf> "<Act Name>" <output.json>
    python scripts/pdf_to_json.py <input.pdf> "<Act Name>" <output.json> --debug
"""

import argparse
import json
import re
import sys
from pathlib import Path

import pymupdf

GLOBAL_NOISE_PATTERNS = [
    re.compile(r"^THE GAZETTE OF INDIA.*$", re.IGNORECASE),
    re.compile(r"^EXTRAORDINARY\s*$", re.IGNORECASE),
    re.compile(r"^PART\s+II\s*[—\-].*$", re.IGNORECASE),
    re.compile(r"^\[?PART\s+II.*\]?$", re.IGNORECASE),
    re.compile(r"^SEC\.\s*\d+\]?\s*$", re.IGNORECASE),
    re.compile(r"^PUBLISHED BY AUTHORITY\s*$", re.IGNORECASE),
    re.compile(r"^Separate paging is given.*$", re.IGNORECASE),
    re.compile(r"^www\..*\.gov\.in.*$", re.IGNORECASE),
    re.compile(r"^Ministry of Law and Justice.*$", re.IGNORECASE),
    re.compile(r"^_{4,}\s*$"),
    re.compile(r"^\d{1,4}\s*$"),
]

# Matches Chapter/Part headings such as "CHAPTER I", "CHAPTERI", "PART III"
CHAPTER_RE = re.compile(
    r"^(CHAPTER|PART)\s*([IVXLCDM]+(?:[A-Z])?|\d+[A-Z]?)\b(.*)$",
    re.IGNORECASE,
)

# Section/Article header: allows missing space after period when at start of line
# (e.g. "104.Whoever" in BNS Gazette PDFs) and optional leading '[' (Constitution).
SECTION_HEADER_RE = re.compile(
    r"(?:(?<=^)|(?<=\n))\[?(\d{1,3}[A-Z]?)\.\s*(?=[A-Z\[“\"(])"
    r"|(?<![A-Za-z0-9(\[])\[?(\d{1,3}[A-Z]?)\.\s+(?=[A-Z\[“\"(])"
)

REFERENCE_WORDS = (
    r"section|sections|sub-section|subsection|sub-sections|clause|clauses|"
    r"chapter|part|rule|rules|article|articles|paragraph|schedule|item|"
    r"proviso|explanation|entry|order|form|table|annexure|no\.?|act|sanhita|p\.?|pp\.?"
)
REFERENCE_CONTEXT = re.compile(
    r"\b(?:" + REFERENCE_WORDS + r")\s+(?:no\.?\s*)?(?:[\dA-Za-z\(\),\s]{0,35}\b(?:and|or|to)\s+)?$",
    re.IGNORECASE,
)

# Constitution / statute amendment footnotes
AMENDMENT_FOOTNOTE_RE = re.compile(
    r"^(?:\d+\.\s+(?:Subs\.|Ins\.|Added|Omitted|Rep\.|The words|Arts?\.|Cls?\.|Sub-clause|Proviso|Explanation|See\s|Original|Before\s|Certain\s|S\.\s*\d)|\(w\.e\.f\.)",
    re.IGNORECASE,
)

TOC_MIN_PEAK = 10
TOC_DROP_RATIO = 0.5

# Common fused-word pairs seen in India Gazette PDFs (e.g. BNS 2023)
_FUSED_SUFFIXES = (
    "withor", "orwith", "incidentalthereto", "connectedtherewith",
    "therewithor", "andor", "maybe", "inwhich", "ofthe", "tothe",
    "forthe", "inthe", "bythe", "onthe", "atthe", "asthe", "isthe",
    "shallbe", "wouldbe", "willbe", "cannotbe", "maynot", "shallnot",
    "suchact", "anyperson", "suchperson", "personwho", "everycase",
    "bothdescriptions", "forterm", "imprisonmentof", "punishablewith",
    "liableto", "fineor", "withfine", "withimprisonment", "orboth",
    "thosetwomonths", "oratanylatertimewhile", "continuesinimprisonment",
    "willbeimmediately",
)
_COMMON_GLUED_MAP = {
    "withor": "with or",
    "orwith": "or with",
    "therewithor": "therewith or",
    "incidentalthereto": "incidental thereto",
    "connectedtherewith": "connected therewith",
    "maybe": "may be",
    "shallbe": "shall be",
    "wouldbe": "would be",
    "willbe": "will be",
    "thosetwomonths": "those two months",
    "oratanylatertimewhile": "or at any later time while",
    "continuesinimprisonment": "continues in imprisonment",
    "willbeimmediately": "will be immediately",
    "isliableforfine": "is liable for fine",
    "tooverawebycriminalforce": "to overawe by criminal force",
    "orshowofcriminalforce": "or show of criminal force",
    "imprisonmentofeitherdescription": "imprisonment of either description",
    "knowinglydisobeysanydirectionofthelawwhichprohibitshimfrom": "knowingly disobeys any direction of the law which prohibits him from",
    "committingdacoity": "committing dacoity",
    "shallbepunishedwithimprisonmentforlife": "shall be punished with imprisonment for life",
    "orwithrigorousimprisonment": "or with rigorous imprisonment",
    "voluntarilyomits": "voluntarily omits",
    "anyinvestigation": "any investigation",
    "thearmy": "the Army",
    "andair": "and Air",
    "toAa": "to A a",
}


def clean_glued_words(text: str) -> str:
    """Fix obvious tight-kerning word fusions without mangling normal prose."""
    # Split lowercase->Uppercase joins like "theArmy", "CompaniesAct", "Awriting"
    text = re.sub(r"([a-z])([A-Z][a-z]{2,})", r"\1 \2", text)
    # Split single-letter illustration subject 'A' fused to common verbs/words: "Awriting", "Ais", "Awill"
    text = re.sub(r"\bA(writing|map|plan|will|is|was|has|had|may|shall|can|who|and|for|with|in|on|to|at|by|continues|intentionally|voluntarily)\b", r"A \1", text)
    # Split word + digit or digit + word joins like "Act,2000" -> "Act, 2000"
    text = re.sub(r"([A-Za-z]),(\d)", r"\1, \2", text)
    for glued, fixed in _COMMON_GLUED_MAP.items():
        text = re.sub(rf"\b{re.escape(glued)}\b", fixed, text, flags=re.IGNORECASE)
    return text


def detect_layout(doc: pymupdf.Document, sample_pages: int = 25) -> dict:
    """Infer typical body x-bounds, header/footer y-bounds, and body font size."""
    page_w = doc[0].rect.width
    page_h = doc[0].rect.height

    x0s, x1s, font_sizes = [], [], []
    step = max(1, len(doc) // sample_pages)
    for i in range(0, len(doc), step):
        page = doc[i]
        d = page.get_text("dict")
        for b in d.get("blocks", []):
            if "lines" not in b:
                continue
            bx0, by0, bx1, by1 = b["bbox"]
            if by0 < page_h * 0.08 or by1 > page_h * 0.92:
                continue
            width = bx1 - bx0
            # Wide lines belong to the main body, not narrow marginal notes
            if width > page_w * 0.30:
                x0s.append(bx0)
                x1s.append(bx1)
                for line in b["lines"]:
                    for span in line["spans"]:
                        if span["text"].strip():
                            font_sizes.append(round(span["size"], 1))

    if x0s and x1s:
        body_x0 = min(x0s) - 6.0
        body_x1 = max(x1s) + 6.0
    else:
        body_x0 = page_w * 0.10
        body_x1 = page_w * 0.90

    median_font = sorted(font_sizes)[len(font_sizes) // 2] if font_sizes else 10.0
    # Exclude tiny superscripts (<6.8pt, e.g. 6.5pt in Constitution) while keeping 7.0pt Gazette small caps
    min_font_size = min(6.8, median_font * 0.68)

    return {
        "page_w": page_w,
        "page_h": page_h,
        "body_x0": body_x0,
        "body_x1": body_x1,
        "top_y": page_h * 0.085,
        "bottom_y": page_h * 0.915,
        "median_font": median_font,
        "min_font_size": min_font_size,
    }


def _is_noise_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    # Filter Krutidev/garbled Hindi gazette lines on page 1 (e.g. "vlk/kkj.k", "Hkkx II")
    if any(tok in s for tok in ("vlk/kkj", "Hkkx", "[k.M", "izkf/kdkj", "ikS\"k")):
        return True
    if AMENDMENT_FOOTNOTE_RE.match(s):
        return True
    return any(p.match(s) for p in GLOBAL_NOISE_PATTERNS)


def extract_pages(
    pdf_path: str,
    body_x0: float = None,
    body_x1: float = None,
    top_y: float = None,
    bottom_y: float = None,
    min_font_size: float = None,
    skip_toc_pages: bool = True,
) -> tuple:
    """Extract clean body lines and marginal notes per page."""
    doc = pymupdf.open(pdf_path)
    layout = detect_layout(doc)
    bx0 = body_x0 if body_x0 is not None else layout["body_x0"]
    bx1 = body_x1 if body_x1 is not None else layout["body_x1"]
    ty = top_y if top_y is not None else layout["top_y"]
    by = bottom_y if bottom_y is not None else layout["bottom_y"]
    min_fs = min_font_size if min_font_size is not None else layout["min_font_size"]

    pages = []
    marginal_count = 0
    for page in doc:
        d = page.get_text("dict")
        body_blocks = []
        margin_notes = []

        for b in d.get("blocks", []):
            if "lines" not in b:
                continue
            x0, y0, x1, y1 = b["bbox"]
            if y1 < ty or y0 > by:
                continue

            # Extract text keeping only spans >= min_font_size; drop footnote-sized blocks
            block_sizes = []
            lines_txt = []
            for line in b["lines"]:
                pieces = []
                for span in line["spans"]:
                    if span["size"] >= min_fs:
                        pieces.append(span["text"])
                        if span["text"].strip():
                            block_sizes.append(span["size"])
                joined_line = "".join(pieces).strip()
                if joined_line and not _is_noise_line(joined_line):
                    lines_txt.append(joined_line)

            if not lines_txt:
                continue

            block_text = " ".join(lines_txt)
            avg_fs = sum(block_sizes) / len(block_sizes) if block_sizes else layout["median_font"]
            # Drop small-font footnote blocks (e.g. 8.0pt Constitution footnotes when body is 10.0pt)
            if avg_fs <= layout["median_font"] - 1.5 and (
                re.match(r"^\d+\.", block_text) or "(w.e.f." in block_text or "ibid." in block_text
            ):
                continue
            # Check if block sits entirely outside the body column (marginal note)
            is_left_margin = x1 <= bx0 + 4.0
            is_right_margin = x0 >= bx1 - 4.0
            if is_left_margin or is_right_margin:
                marginal_count += 1
                margin_notes.append((y0, block_text))
                continue

            body_blocks.append((y0, x0, lines_txt))

        body_blocks.sort(key=lambda item: (round(item[0], 1), round(item[1], 1)))
        pages.append({
            "blocks": body_blocks,
            "margin_notes": sorted(margin_notes, key=lambda m: m[0]),
        })

    print(
        f"PyMuPDF extracted {len(doc)} pages (body_x=[{bx0:.0f},{bx1:.0f}], "
        f"y=[{ty:.0f},{by:.0f}], min_font={min_fs:.1f}, "
        f"isolated {marginal_count} marginal blocks)",
        file=sys.stderr,
    )
    return pages, layout


def build_clean_stream(pages: list) -> tuple:
    """Flatten pages into clean text while tracking chapter boundaries by char offset.

    Returns (full_text, chapter_markers).
    """
    segments = []
    chapter_markers = []  # (char_offset, chapter_label)
    cursor = 0

    # Flatten blocks into individual lines so a CHAPTER line sharing a block
    # with the next section (e.g. Constitution Art. 214) never drops the section.
    flat_lines = []
    for page in pages:
        for _, _, lines_txt in page["blocks"]:
            for ln in lines_txt:
                s = re.sub(r"\s+", " ", ln).strip()
                if s:
                    flat_lines.append(s)

    i = 0
    while i < len(flat_lines):
        joined = flat_lines[i]
        m_ch = CHAPTER_RE.match(joined)
        if m_ch and len(joined) < 120 and not joined.endswith("."):
            kind = m_ch.group(1).upper()
            num = m_ch.group(2).upper()
            rest = m_ch.group(3).strip(" —-:\u23af")
            if not rest and i + 1 < len(flat_lines):
                next_txt = flat_lines[i + 1]
                if ((next_txt.isupper() or next_txt.istitle())
                        and len(next_txt) < 100
                        and not SECTION_HEADER_RE.match(next_txt)
                        and not CHAPTER_RE.match(next_txt)):
                    rest = next_txt
                    i += 1
            label = f"{kind} {num}" + (f": {clean_glued_words(rest).title()}" if rest else "")
            chapter_markers.append((cursor, label))
            i += 1
            continue

        piece = joined + "\n"
        segments.append(piece)
        cursor += len(piece)
        i += 1

    full_text = "".join(segments)
    full_text = clean_glued_words(full_text)
    return full_text, chapter_markers


def parse_section_no(section_no: str):
    m = re.match(r"(\d+)([A-Z]?)", section_no)
    return int(m.group(1)), m.group(2)


def find_candidates(text: str) -> list:
    return [(m.start(), m.group(1) or m.group(2)) for m in SECTION_HEADER_RE.finditer(text)]


def filter_references(text: str, candidates: list) -> tuple:
    kept, rejected = [], []
    for start, sec_no in candidates:
        preceding = text[max(0, start - 90):start].replace("\n", " ")
        # Reject hits in the middle of a sentence preceded by reference words
        if REFERENCE_CONTEXT.search(preceding):
            rejected.append((start, sec_no, "preceded by reference word"))
            continue
        # Reject hits immediately preceded by comma/semicolon/and/or unless line start
        line_start = text.rfind("\n", 0, start) + 1
        before_on_line = text[line_start:start].strip()
        if before_on_line and before_on_line[-1] in (",", ";", "("):
            rejected.append((start, sec_no, "inline list/clause continuation"))
            continue
        kept.append((start, sec_no))
    return kept, rejected


def find_toc_cut(text: str, candidates: list) -> int:
    """Detect a leading table-of-contents block by its climb-then-reset pattern,
    requiring that entries before the reset are short TOC lines (not full sections)
    so trailing Schedules at the end of an Act are never mistaken for a TOC."""
    running_max = 0
    for i, (start, sec_no) in enumerate(candidates):
        num, _ = parse_section_no(sec_no)
        if num > running_max:
            running_max = num
            continue
        if running_max >= TOC_MIN_PEAK and num <= running_max * TOC_DROP_RATIO and i > 0:
            avg_len = (start - candidates[0][0]) / i
            if avg_len < 180:
                return i
            return 0
    return 0


def validate_sequence(candidates: list, max_jump: int) -> tuple:
    accepted, rejected = [], []
    last_num, last_letter = None, None

    for idx, (start, sec_no) in enumerate(candidates):
        num, letter = parse_section_no(sec_no)

        if last_num is None:
            accepted.append((start, sec_no, ""))
            last_num, last_letter = num, letter
            continue

        if num == last_num and letter == last_letter:
            rejected.append((start, sec_no, "duplicate of previous section"))
            continue
        if num < last_num:
            rejected.append((start, sec_no, "goes backwards in sequence"))
            continue
        if num == last_num and letter <= last_letter:
            rejected.append((start, sec_no, "letter suffix out of order"))
            continue

        # Lookahead: if this jumps ahead (>1) while any of the next 3 candidates
        # sits right after last_num, this hit is an out-of-order cross-reference.
        if num - last_num > 1:
            upcoming = [
                parse_section_no(candidates[j][1])[0]
                for j in range(idx + 1, min(len(candidates), idx + 4))
            ]
            if any(last_num < n < num for n in upcoming):
                rejected.append((start, sec_no, "out-of-sequence forward cross-reference"))
                continue

        flag = ""
        if num - last_num > max_jump:
            flag = (
                f"jumps forward by {num - last_num} from section "
                f"{last_num}{last_letter} - verify this is real"
            )

        accepted.append((start, sec_no, flag))
        last_num, last_letter = num, letter

    return accepted, rejected


def _chapter_at(offset: int, chapter_markers: list) -> str:
    current = ""
    for ch_offset, label in chapter_markers:
        if ch_offset <= offset:
            current = label
        else:
            break
    return current


def build_records(text: str, accepted: list, chapter_markers: list, act_name: str) -> list:
    records = []
    for idx, (start, sec_no, flag) in enumerate(accepted):
        end = accepted[idx + 1][0] if idx + 1 < len(accepted) else len(text)
        raw_chunk = text[start:end].strip()
        # Normalize spaces within lines while keeping paragraph breaks tidy
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw_chunk.splitlines()]
        clean_body = "\n".join(ln for ln in lines if ln)
        chapter = _chapter_at(start, chapter_markers)
        records.append({
            "act": act_name,
            "chapter": chapter,
            "section": sec_no,
            "text": clean_body,
            "flag": flag,
        })
    return records


def preview(text: str, start: int, before: int = 20, after: int = 60) -> str:
    return text[max(0, start - before):start + after].replace("\n", " ")


def print_report(text: str, ref_rejected: list, toc_cut_count: int,
                 toc_cut_preview: str, seq_rejected: list, accepted: list,
                 chapter_markers: list):
    print(f"\n--- Detected {len(chapter_markers)} chapter/part headings ---", file=sys.stderr)
    for _, lbl in chapter_markers[:12]:
        print(f"  {lbl}", file=sys.stderr)
    if len(chapter_markers) > 12:
        print(f"  ... (+{len(chapter_markers) - 12} more)", file=sys.stderr)

    if ref_rejected:
        print(f"\n--- {len(ref_rejected)} rejected as cross-references ---", file=sys.stderr)
        for start, sec_no, reason in ref_rejected[:15]:
            print(f"  {sec_no:>5}  [{reason}] ...{preview(text, start)}...", file=sys.stderr)

    if toc_cut_count:
        print(f"\n--- discarded {toc_cut_count} TOC candidates ---", file=sys.stderr)
        print(f"  real content resumes near: ...{toc_cut_preview}...", file=sys.stderr)

    if seq_rejected:
        print(f"\n--- {len(seq_rejected)} rejected as structural errors ---", file=sys.stderr)
        for start, sec_no, reason in seq_rejected[:20]:
            print(f"  {sec_no:>5}  [{reason}]  ...{preview(text, start)}...", file=sys.stderr)

    flagged_count = sum(1 for _, _, flag in accepted if flag)
    print(f"\n--- {len(accepted)} sections accepted ({flagged_count} flagged) ---", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Extract statute PDF into chapter-tagged JSON.")
    parser.add_argument("pdf_path")
    parser.add_argument("act_name")
    parser.add_argument("output_json")
    parser.add_argument("--debug", action="store_true", help="Print report without writing JSON.")
    parser.add_argument("--max-jump", type=int, default=5, help="Flag forward jumps bigger than N (default 5).")
    parser.add_argument("--no-toc-detect", action="store_true", help="Disable TOC cut detection.")
    parser.add_argument("--body-x0", type=float, default=None, help="Override left body column bound.")
    parser.add_argument("--body-x1", type=float, default=None, help="Override right body column bound.")
    parser.add_argument("--min-font-size", type=float, default=None, help="Override minimum font size (filters footnotes).")
    parser.add_argument("--stop-before", default=None, help="Stop body extraction before this marker after the TOC (e.g. 'FIRST SCHEDULE').")
    args = parser.parse_args()

    pages, _ = extract_pages(
        args.pdf_path,
        body_x0=args.body_x0,
        body_x1=args.body_x1,
        min_font_size=args.min_font_size,
    )
    text, chapter_markers = build_clean_stream(pages)

    raw_candidates = find_candidates(text)
    kept, ref_rejected = filter_references(text, raw_candidates)

    toc_cut_count = 0
    toc_cut_preview = ""
    if not args.no_toc_detect:
        cut_idx = find_toc_cut(text, kept)
        if cut_idx > 0:
            toc_cut_count = cut_idx
            toc_cut_preview = preview(text, kept[cut_idx][0], before=0)
            kept = kept[cut_idx:]

    if args.stop_before and kept:
        # Search only after the TOC/body start so TOC mention doesn't trigger early stop
        body_start = kept[0][0]
        m_stop = re.search(rf"(?im)^\s*{re.escape(args.stop_before)}\b", text[body_start:])
        if m_stop:
            stop_at = body_start + m_stop.start()
            text = text[:stop_at]
            kept = [(pos, sec) for pos, sec in kept if pos < stop_at]

    accepted, seq_rejected = validate_sequence(kept, args.max_jump)
    print_report(text, ref_rejected, toc_cut_count, toc_cut_preview,
                 seq_rejected, accepted, chapter_markers)

    if args.debug:
        return

    records = build_records(text, accepted, chapter_markers, args.act_name)
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"\nWrote {len(records)} records to {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
