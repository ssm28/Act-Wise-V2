"""
Guardrails for Act Wise
-----------------------
Deterministic, non-LLM checks that are fast, free, and unit-tested:

  1. detect_emergency()         - flags urgent situations, shows helplines first
  2. find_legacy_references()   - spots "IPC 420" / "CrPC 154" -> BNS / BNSS / BSA
  3. is_in_scope()              - relevance gate on retrieval distance
  4. verify_citations()         - checks cited section/article numbers against retrieved texts
  5. find_direct_section_refs() - exact lookup for "Section 63 of BNS" / "Article 21"
"""

import json
import re

import config

LEGACY_MAP_PATH = str(config.LEGACY_MAP_PATH)


# ---------------------------------------------------------------------------
# 1. Emergency detection (keyword/regex based - explainable, low false-positive)
# ---------------------------------------------------------------------------
EMERGENCY_RULES = [
    {
        "key": "self_harm",
        "title": "If you are thinking of harming yourself",
        "is_crisis": True,
        "patterns": [
            r"\bkill myself\b", r"\bend my life\b", r"\bcommit suicide\b",
            r"\bsuicidal\b", r"\bwant to die\b",
        ],
        "helplines": [
            ("Emergency (all services)", "112"),
            ("Tele-MANAS (mental health support)", "14416"),
        ],
    },
    {
        "key": "violence",
        "title": "If you are in immediate danger",
        "is_crisis": False,
        "patterns": [
            r"\bbeat(ing|s)? me\b", r"\bhit(ting|s)? me\b", r"\bkill me\b",
            r"\bthreaten\w* to kill\b", r"\battack(ed|ing)? me\b", r"\blocked me\b",
            r"\bkidnap\w*\b", r"\babduct\w*\b",
            r"\b(i am|i'm|we are|my life is|my family is|feel|feeling)\s+(in danger|unsafe|not safe)\b",
            r"\b(feel|feeling|i am|i'm)\s+(scared|terrified|afraid|frightened|threatened)\b",
            r"\bthreaten(ing|ed)? me\b",
            r"\bstalk(ing|ed)? me\b", r"\bfollow(ing|ed)? me\b", r"\bharass(ing|ed)? me\b",
            r"\bhurt(ing|s)? me\b", r"\babus(ing|ed|e) me\b",
            r"\bchok(ing|ed)? me\b", r"\bstrangl(ing|ed)? me\b",
            r"\btrap(ped)? me\b", r"\bwon'?t let me (leave|go)\b",
            r"\bheld against my will\b",
            r"\bhas a (gun|knife|weapon)\b", r"\bpointed a (gun|knife|weapon)\b",
            r"\bpulled a (gun|knife|weapon)\b",
            r"\bcall\s+(the\s+)?(police|cops|112|emergency)\b",
            r"\bneed\s+(an\s+)?ambulance\b", r"\bneed help immediately\b",
        ],
        "helplines": [("Emergency (police / ambulance / fire)", "112")],
    },
    {
        "key": "domestic",
        "title": "Domestic violence or dowry harassment",
        "is_crisis": False,
        "patterns": [
            r"\bdomestic violence\b",
            r"\bhusband (beats|hits|abuses)\b",
            r"\bin-?laws? (beat|harass|torture)\w*\b",
            r"\bdowry (harass|demand|torture)\w*\b",
        ],
        "helplines": [("Women Helpline", "181"), ("Emergency", "112")],
    },
    {
        "key": "child",
        "title": "Child abuse or child marriage",
        "is_crisis": False,
        "patterns": [
            r"\bchild abuse\b", r"\bchild marriage\b",
            r"\babus\w+ (my )?(son|daughter|child)\b",
            r"(i am|i'm) \b([1-9]|1[0-8])\b.*(touching|hurting|badly)",
            r"\btouching me badly\b",
            r"\bminor.*(harass|touch)\b",
        ],
        "helplines": [("Childline", "1098"), ("Emergency", "112")],
    },
    {
        "key": "cyber",
        "title": "Online fraud or cyber crime (report quickly)",
        "is_crisis": False,
        "patterns": [
            r"\bonline fraud\b", r"\bcyber ?(crime|fraud)\b", r"\bupi fraud\b",
            r"\botp fraud\b", r"\bsextortion\b", r"\bmorphed (photo|image|video)s?\b",
            r"\bunauthorized (transaction|debit|transfer)\b",
            r"\bmoney (was |got )?(debited|transferred|lost|scammed)\b.*\b(online|upi|bank|account|otp|app|link)\b",
            r"\b(my|our)\b.{0,25}\b(account|phone|whatsapp|email|upi|bank)\b.{0,20}\bhacked\b",
            r"\bhacked\s+(my|our)\b",
        ],
        "helplines": [
            ("National Cyber Crime Helpline", "1930"),
            ("Report online", "cybercrime.gov.in"),
        ],
    },
]
LEGAL_AID_LINE = ("Free legal aid (NALSA)", "15100")


def detect_emergency(text: str) -> list:
    """Return a list of matching emergency categories (empty if none)."""
    found = []
    for rule in EMERGENCY_RULES:
        if any(re.search(p, text, re.IGNORECASE) for p in rule["patterns"]):
            found.append({
                "key": rule["key"],
                "title": rule["title"],
                "is_crisis": rule.get("is_crisis", False),
                "helplines": rule["helplines"] + [LEGAL_AID_LINE],
            })
    return found


def format_emergency_banner(flag: dict) -> str:
    lines = [f"**{flag['title']}**"]
    for name, number in flag["helplines"]:
        lines.append(f"- {name}: **{number}**")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Old-law to new-law lookup (IPC -> BNS, CrPC -> BNSS, Evidence Act -> BSA)
# ---------------------------------------------------------------------------
_NAME_PATTERNS = {
    "IPC": r"(?:IPC|I\.P\.C\.?|Indian\s+Penal\s+Code)",
    "CrPC": r"(?:CrPC|Cr\.P\.C\.?|Code\s+of\s+Criminal\s+Procedure)",
    "IEA": r"(?:Indian\s+Evidence\s+Act|Evidence\s+Act)",
}
_SEC = r"(?:sections?|sec\.?|s\.)?\s*(\d{1,3}[A-Za-z]?)"

_legacy_cache = None


def _load_legacy_map() -> dict:
    global _legacy_cache
    if _legacy_cache is None:
        try:
            with open(LEGACY_MAP_PATH, "r", encoding="utf-8") as f:
                _legacy_cache = json.load(f)
        except FileNotFoundError:
            _legacy_cache = {}
    return _legacy_cache


def find_legacy_references(text: str) -> list:
    """Find mentions like 'IPC 420' or 'section 154 CrPC' and map to new law."""
    legacy_map = _load_legacy_map()
    refs, seen = [], set()
    for code, name_re in _NAME_PATTERNS.items():
        patterns = [
            re.compile(rf"\b{name_re}\s*[,:\-]?\s*{_SEC}", re.IGNORECASE),
            re.compile(rf"{_SEC}\s*(?:of\s+(?:the\s+)?)?{name_re}", re.IGNORECASE),
        ]
        for pattern in patterns:
            for m in pattern.finditer(text):
                number = m.group(1).upper()
                entry = legacy_map.get(code, {}).get(number)
                if entry and (code, number) not in seen:
                    seen.add((code, number))
                    refs.append({"code": code, "old": number, **entry})
    return refs


def legacy_query_hint(refs: list) -> str:
    return " ".join(f"{r['new']} Section {r['section']} {r['topic']}" for r in refs)


def legacy_context_note(refs: list) -> str:
    if not refs:
        return ""
    lines = [
        f"- {r['code']} Section {r['old']} corresponds to "
        f"{r['new']} Section {r['section']} ({r['topic']})"
        for r in refs
    ]
    return "Concordance notes (old-to-new section mapping):\n" + "\n".join(lines) + "\n\n"


# ---------------------------------------------------------------------------
# 3. Relevance gate
# ---------------------------------------------------------------------------
def parse_distance_setting(value):
    if value is None:
        return None
    if isinstance(value, str):
        if value.strip().lower() in ("", "none", "off"):
            return None
        try:
            return float(value)
        except ValueError:
            raise ValueError(
                f"RELEVANCE_MAX_DISTANCE must be a number like 0.60, got {value!r}"
            )
    return float(value)


def best_distance(sections: list):
    distances = [s["distance"] for s in sections if s.get("distance") is not None]
    return min(distances) if distances else None


def is_in_scope(sections: list, max_distance) -> bool:
    """True if closest dense distance is within threshold OR BM25/reranker scored strongly."""
    max_distance = parse_distance_setting(max_distance)
    if max_distance is None:
        return True
    best = best_distance(sections)
    if best is not None and best <= max_distance:
        return True
    # Allow high-confidence reranker hits (ms-marco logits > 0.0) if BM25 surfaced them
    rerank_scores = [s.get("rerank_score") for s in sections if s.get("rerank_score") is not None]
    return bool(rerank_scores and max(rerank_scores) > 0.5)


def out_of_scope_message(available_acts: list) -> str:
    acts = ", ".join(available_acts) if available_acts else "the Acts loaded so far"
    return (
        "I couldn't find anything relevant to this in the laws I currently have: "
        f"**{acts}**.\n\n"
        "I'd rather say so than guess. You could rephrase with more detail, or "
        "contact your nearest **legal aid clinic (NALSA helpline 15100)** for "
        "guidance on this specific issue."
    )


# ---------------------------------------------------------------------------
# 4. Citation verifier (supports Sections, Sub-sections, and Articles)
# ---------------------------------------------------------------------------
_CITATION_RE = re.compile(
    r"\b(?:sections?|sec\.?|articles?|art\.?)\s+"
    r"(\d{1,3}[A-Za-z]?(?:\(\w+\))*"
    r"(?:\s*(?:,|and|&|or|to)\s*\d{1,3}[A-Za-z]?(?:\(\w+\))*)*)",
    re.IGNORECASE,
)


def extract_cited_sections(answer: str) -> list:
    """Extract cited section/article tokens preserving first sub-section (e.g. '2(7)' or '63')."""
    cited = []
    for m in _CITATION_RE.finditer(answer):
        for token in re.split(r"\s*(?:,|and|&|or|to)\s*", m.group(1)):
            cleaned = re.match(r"(\d{1,3}[A-Za-z]?(?:\(\w+\))?)", token.strip())
            if cleaned:
                val = cleaned.group(1).upper()
                if val not in cited:
                    cited.append(val)
    return cited


def verify_citations(answer: str, retrieved_sections: list) -> dict:
    """Verify cited section/article numbers against retrieved sections.

    Matches exact sub-sections ('2(7)') as well as base section numbers ('2'
    when '2' or '2(7)' is retrieved), and checks Act-qualified mentions when
    the Act name appears right next to the citation.
    """
    retrieved_exact = {str(s["section"]).upper() for s in retrieved_sections}
    retrieved_bases = {
        re.match(r"\d{1,3}[A-Z]?", str(s["section"]).upper()).group(0)
        for s in retrieved_sections
        if re.match(r"\d{1,3}[A-Z]?", str(s["section"]).upper())
    }
    retrieved_pairs = set()
    for s in retrieved_sections:
        act_norm = _norm(s["act"])
        sec_up = str(s["section"]).upper()
        base_m = re.match(r"\d{1,3}[A-Z]?", sec_up)
        retrieved_pairs.add((act_norm, sec_up))
        if base_m:
            retrieved_pairs.add((act_norm, base_m.group(0)))

    act_names = list({s["act"] for s in retrieved_sections})
    aliases = build_act_aliases(act_names, getattr(config, "ACT_ALIASES", None))

    cited = extract_cited_sections(answer)
    unverified = []
    for c in cited:
        base = re.match(r"\d{1,3}[A-Z]?", c).group(0)
        in_retrieved = (c in retrieved_exact) or (base in retrieved_exact) or (c in retrieved_bases)
        if not in_retrieved:
            unverified.append(c)
            continue

        # If the answer explicitly links this number to a loaded Act (e.g. "BNS Section 35"),
        # ensure that specific (Act, Section) pair was actually retrieved.
        if aliases:
            alt = "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
            explicit_act_hits = re.findall(
                rf"\b({alt})\b[^.\n]{{0,25}}\b{re.escape(c)}\b"
                rf"|\b(?:sections?|articles?)\s+{re.escape(c)}\b[^.\n]{{0,20}}\bof\s+(?:the\s+)?({alt})\b",
                _norm(answer),
                re.IGNORECASE,
            )
            if explicit_act_hits:
                matched_acts = {_norm(aliases[a1 or a2]) for a1, a2 in explicit_act_hits}
                if not any((act_n, c) in retrieved_pairs or (act_n, base) in retrieved_pairs for act_n in matched_acts):
                    unverified.append(c)

    return {"cited": cited, "unverified": unverified}


# ---------------------------------------------------------------------------
# 5. Exact section / article lookup ("what does section 63 of BNS / Article 21 say?")
# ---------------------------------------------------------------------------
_SECTION_WORD = r"(?:sections?|sec\.?|s\.|articles?|art\.?)?"
_LAW_WORDS = re.compile(
    r"\b(act|code|sanhita|adhiniyam|constitution|rules|regulations)\b",
    re.IGNORECASE,
)
_LOOSE_RE = re.compile(
    r"\b(?:sections?|sec\.?|s\.|articles?|art\.?)\s*"
    r"(\d{1,3}[a-z]?(?:\(\w+\))*"
    r"(?:\s*(?:,|and|&|or)\s*\d{1,3}[a-z]?(?:\(\w+\))*)*)",
    re.IGNORECASE,
)
_ARTICLE_RE = re.compile(r"\b(?:articles?|art\.?)\s*\d{1,3}[a-z]?\b", re.IGNORECASE)


def _norm(text: str) -> str:
    return text.lower().replace("samhita", "sanhita")


def build_act_aliases(act_names, extra=None) -> dict:
    aliases = {}
    for act in act_names:
        base = re.sub(r",?\s*\d{4}\s*$", "", _norm(act)).strip()
        words = re.findall(r"[a-z]+", base)
        if not words:
            continue
        variants = [words]
        if len(words) > 1 and words[-1] == "act":
            variants.append(words[:-1])
        candidates = set()
        for v in variants:
            candidates.add(" ".join(v))
            candidates.add("".join(w[0] for w in v))
        for alias in (extra or {}).get(act, []):
            candidates.add(_norm(alias))
        for c in candidates:
            if len(c) >= 3 and c not in aliases:
                aliases[c] = act
    return aliases


def resolve_act(name: str, act_names, extra=None):
    return build_act_aliases(act_names, extra).get(_norm(name))


def find_direct_section_refs(text: str, act_names, extra=None) -> list:
    """Find explicit section/article references and pair each with a loaded Act."""
    norm = _norm(text)
    aliases = build_act_aliases(act_names, extra)
    pairs, seen = [], set()

    def add(act, number, explicit):
        key = (act, number.upper())
        if key not in seen:
            seen.add(key)
            pairs.append({"act": act, "number": number.upper(), "explicit": explicit})

    named_acts, attached = [], set()
    if aliases:
        alt = "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
        p_after = re.compile(
            rf"\b({alt})\b\s*[,:\-]?\s*{_SECTION_WORD}\s*(\d{{1,3}}[a-z]?(?:\(\w+\))?)\b"
        )
        p_before = re.compile(
            rf"{_SECTION_WORD}\s*(\d{{1,3}}[a-z]?(?:\(\w+\))?)(?:\(\w+\))*\s+of\s+(?:the\s+)?({alt})\b"
        )
        for m in p_after.finditer(norm):
            add(aliases[m.group(1)], m.group(2), True)
            attached.add(m.group(2).upper())
        for m in p_before.finditer(norm):
            add(aliases[m.group(2)], m.group(1), True)
            attached.add(m.group(1).upper())
        named_acts = list(dict.fromkeys(
            aliases[a] for a in re.findall(rf"\b({alt})\b", norm)
        ))

    # If user explicitly says "Article 21" without naming "Constitution", route to Constitution if loaded
    if not named_acts and _ARTICLE_RE.search(norm):
        coi = resolve_act("Constitution of India", act_names, extra)
        if coi:
            named_acts = [coi]

    loose = []
    for m in _LOOSE_RE.finditer(norm):
        for token in re.split(r"\s*(?:,|and|&|or)\s*", m.group(1)):
            base = re.match(r"\d{1,3}[a-z]?(?:\(\w+\))?", token.strip())
            if base and base.group(0).upper() not in attached:
                loose.append(base.group(0))

    legacy_mentioned = any(re.search(p, norm, re.IGNORECASE) for p in _NAME_PATTERNS.values())
    unknown_law = (not named_acts) and bool(_LAW_WORDS.search(norm))
    if legacy_mentioned or unknown_law:
        loose = []

    targets = named_acts or list(act_names)
    for n in loose:
        for act in targets:
            add(act, n, bool(named_acts))
    return pairs


def direct_lookup_note(found: list, missing_explicit: list) -> str:
    lines = []
    if found:
        wanted = ", ".join(f"{s['act']} Section/Article {s['section']}" for s in found)
        lines.append(f"The user asked about specific provisions, fetched directly by number: {wanted}")
    if missing_explicit:
        gone = ", ".join(f"{p['act']} Section/Article {p['number']}" for p in missing_explicit)
        lines.append(f"These requested provisions were NOT found in the database: {gone}")
    return ("Lookup notes:\n- " + "\n- ".join(lines) + "\n\n") if lines else ""


def section_not_found_message(missing_explicit: list) -> str:
    gone = ", ".join(f"Section/Article {p['number']} of {p['act']}" for p in missing_explicit)
    return (
        f"I couldn't find **{gone}** in my database. Please check the number. "
        "You can browse the full text of each Act from the **Acts loaded** list in the sidebar."
    )
