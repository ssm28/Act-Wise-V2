"""
Act Wise: Indian Legal Guidance Assistant (Streamlit UI)
---------------------------------------------------------
Run locally:
    streamlit run app.py
"""

import os
import re
import sqlite3
import time
import uuid
from contextlib import closing

import chromadb
import streamlit as st
from sentence_transformers import CrossEncoder, SentenceTransformer

import config

# Override config with Streamlit Secrets on Streamlit Cloud (if present).
_SECRET_KEYS = (
    "LLM_PROVIDER",
    "LLM_API_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL_NAME",
    "LLM_TEMPERATURE",
    "LLM_REASONING_EFFORT",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_MODEL_NAME",
    "RELEVANCE_MAX_DISTANCE",
    "LOG_INTERACTIONS",
    "STREAM_SMOOTHING_SECONDS",
)
try:
    for _key in _SECRET_KEYS:
        if _key in st.secrets:
            setattr(config, _key, st.secrets[_key])
except Exception:
    pass

from src import guardrails, storage
from src.rag import (
    CHROMA_DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    FTS_DB_PATH,
    RERANKER_MODEL_NAME,
    ask_llm_stream,
    build_context_block,
    build_user_turn,
    lookup_sections,
    retrieve_sections,
    rewrite_followup_query,
)

try:
    RELEVANCE_MAX_DISTANCE = guardrails.parse_distance_setting(
        getattr(config, "RELEVANCE_MAX_DISTANCE", 0.46)
    )
    THRESHOLD_SETTING_INVALID = False
except ValueError:
    RELEVANCE_MAX_DISTANCE = 0.46
    THRESHOLD_SETTING_INVALID = True

LOGGING_ENABLED = bool(getattr(config, "LOG_INTERACTIONS", False))
STREAM_DELAY = float(getattr(config, "STREAM_SMOOTHING_SECONDS", 0.01))

ASSETS_DIR = str(config.ASSETS_DIR)
LOGO_PATH = os.path.join(ASSETS_DIR, "logo.png")
BOT_AVATAR_PATH = os.path.join(ASSETS_DIR, "bot_avatar.png")
BOT_AVATAR = BOT_AVATAR_PATH if os.path.exists(BOT_AVATAR_PATH) else ":material/balance:"

st.set_page_config(
    page_title="Act Wise · Indian Legal Assistant",
    page_icon=LOGO_PATH if os.path.exists(LOGO_PATH) else ":material/balance:",
    layout="centered",
)

if os.path.exists(LOGO_PATH):
    st.logo(LOGO_PATH, size="large")

LOGGING_OK = False
if LOGGING_ENABLED:
    try:
        storage.init_db()
        LOGGING_OK = True
    except Exception:
        LOGGING_OK = False

STATUTE_CARDS = [
    {
        "title": "Consumer Protection Act, 2019",
        "icon": ":material/shopping_bag:",
        "summary": "Defective goods, refused refunds, misleading ads, e-commerce & consumer commissions.",
        "example": "A shop refuses to refund a defective phone. What should I do?",
    },
    {
        "title": "Bharatiya Nyaya Sanhita, 2023",
        "icon": ":material/gavel:",
        "summary": "Criminal offences, cheating, theft, harassment, threats & penalties (replaces IPC).",
        "example": "Someone cheated me using a fake online job offer (IPC 420).",
    },
    {
        "title": "Bharatiya Nagarik Suraksha Sanhita, 2023",
        "icon": ":material/local_police:",
        "summary": "FIR registration, Zero FIR, police arrest rules, bail & maintenance (replaces CrPC).",
        "example": "Police refused to register my FIR. What are my options?",
    },
    {
        "title": "Constitution of India",
        "icon": ":material/account_balance:",
        "summary": "Fundamental Rights (Articles 12–35), writs in Supreme Court & High Courts, duties.",
        "example": "What does Article 21 of the Constitution protect?",
    },
]

QUICK_CHIPS = {
    ":material/swap_horiz: IPC 420 → BNS": "What is the new BNS section for IPC 420 cheating?",
    ":material/receipt_long: Online fake product": "I received a fake product from an online store. What can I do?",
    ":material/verified_user: Anticipatory bail": "How does anticipatory bail work if I fear arrest on a false complaint?",
    ":material/schedule: Consumer complaint limit": "What is the time limit to file a consumer complaint?",
}


# ---------------------------------------------------------------------------
# Helpers & cached resources
# ---------------------------------------------------------------------------
def section_sort_key(section_str):
    m = re.match(r"(\d+)([A-Za-z]*)", str(section_str))
    return (int(m.group(1)), m.group(2)) if m else (999999, str(section_str))


def unit_label(act_name: str) -> str:
    return "Article" if "constitution" in act_name.lower() else "Section"


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@st.cache_resource
def load_reranker():
    return CrossEncoder(RERANKER_MODEL_NAME) if RERANKER_MODEL_NAME else None


@st.cache_resource
def load_collection():
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    return client.get_or_create_collection(COLLECTION_NAME)


@st.cache_data(ttl=3600)
def get_available_acts(_collection) -> list:
    if os.path.exists(FTS_DB_PATH):
        try:
            with closing(sqlite3.connect(FTS_DB_PATH)) as conn:
                rows = conn.execute("SELECT DISTINCT act FROM sections_full ORDER BY act").fetchall()
                if rows:
                    return [r[0] for r in rows]
        except Exception:
            pass
    data = _collection.get(include=["metadatas"])
    return sorted(set(m["act"] for m in data["metadatas"])) if data["metadatas"] else []


@st.cache_data(ttl=3600)
def get_total_section_count(_collection) -> int:
    if os.path.exists(FTS_DB_PATH):
        try:
            with closing(sqlite3.connect(FTS_DB_PATH)) as conn:
                return int(conn.execute("SELECT COUNT(*) FROM sections_full").fetchone()[0])
        except Exception:
            pass
    return _collection.count()


@st.cache_data(ttl=3600)
def get_act_sections(_collection, act_name: str) -> list:
    if os.path.exists(FTS_DB_PATH):
        try:
            with closing(sqlite3.connect(FTS_DB_PATH)) as conn:
                rows = conn.execute(
                    "SELECT section, chapter, text FROM sections_full WHERE act = ?",
                    (act_name,),
                ).fetchall()
                if rows:
                    secs = [{"section": r[0], "chapter": r[1], "text": r[2]} for r in rows]
                    return sorted(secs, key=lambda s: section_sort_key(s["section"]))
        except Exception:
            pass

    result = _collection.get(where={"act": act_name}, include=["metadatas", "documents"])
    grouped = {}
    for m, d in zip(result["metadatas"], result["documents"]):
        sec = str(m["section"])
        grouped.setdefault(sec, {"section": sec, "chapter": m.get("chapter", ""), "parts": []})
        grouped[sec]["parts"].append((m.get("chunk_index", 0), d))
    sections = []
    for item in grouped.values():
        item["parts"].sort(key=lambda x: x[0])
        sections.append({
            "section": item["section"],
            "chapter": item["chapter"],
            "text": "\n".join(p[1] for p in item["parts"]),
        })
    return sorted(sections, key=lambda s: section_sort_key(s["section"]))


def save_feedback(interaction_id, widget_key):
    value = st.session_state.get(widget_key)
    if value is not None and LOGGING_OK:
        try:
            storage.set_feedback(interaction_id, int(value))
        except Exception:
            pass


def smooth(chunks, delay):
    for chunk in chunks:
        if delay <= 0:
            yield chunk
            continue
        for piece in re.findall(r"\S+\s*|\s+", chunk):
            yield piece
            time.sleep(delay)


def build_case_markdown(messages: list) -> str:
    lines = ["# Act Wise — Case Summary", "", "_General legal information, not legal advice._", ""]
    for m in messages:
        role = "User" if m["role"] == "user" else "Act Wise"
        lines.append(f"## {role}")
        lines.append(m["content"])
        if m.get("sections"):
            refs = ", ".join(
                f"{s['act']} {unit_label(s['act'])} {s['section']}" for s in m["sections"]
            )
            lines.append(f"\n_Sources: {refs}_")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Dialogs
# ---------------------------------------------------------------------------
@st.dialog("Emergency helplines (India)")
def show_helplines_dialog():
    st.caption("If you or someone nearby is in immediate danger, contact official services right away.")
    rows = [
        {"Service": "All-in-One Emergency (Police / Ambulance / Fire)", "Number": "112"},
        {"Service": "Women Helpline", "Number": "181"},
        {"Service": "Childline", "Number": "1098"},
        {"Service": "National Cyber Crime Helpline", "Number": "1930 / cybercrime.gov.in"},
        {"Service": "Tele-MANAS (24/7 Mental Health Support)", "Number": "14416"},
        {"Service": "NALSA Free Legal Aid", "Number": "15100"},
    ]
    st.table(rows)


@st.dialog("Old-to-new law concordance (IPC / CrPC / IEA)")
def show_concordance_dialog():
    st.caption("Quick reference loaded from data/legacy_law_map.json (verify against official Gazette tables).")
    legacy_map = guardrails._load_legacy_map()
    code_choice = st.segmented_control(
        "Legacy statute",
        options=["IPC", "CrPC", "IEA"],
        default="IPC",
        label_visibility="collapsed",
    ) or "IPC"
    search_term = st.text_input(
        "Filter by section number or topic",
        placeholder="e.g. 420, cheating, bail, FIR",
        label_visibility="collapsed",
    ).strip().lower()
    entries = legacy_map.get(code_choice, {})
    rows = []
    for old_sec, info in entries.items():
        if search_term and (
            search_term not in old_sec.lower()
            and search_term not in str(info.get("section", "")).lower()
            and search_term not in info.get("topic", "").lower()
        ):
            continue
        rows.append({
            f"{code_choice} Sec": old_sec,
            "New Law": info.get("new", ""),
            "New Sec": info.get("section", ""),
            "Topic": info.get("topic", ""),
        })
    if rows:
        st.dataframe(rows, width="stretch", hide_index=True)
    else:
        st.caption("No matching concordance entries.")


# ---------------------------------------------------------------------------
# Load models & store
# ---------------------------------------------------------------------------
model = load_embedding_model()
reranker = load_reranker()
collection = load_collection()
available_acts = get_available_acts(collection)
total_sections = get_total_section_count(collection)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "view" not in st.session_state:
    st.session_state.view = "chat"
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:12]
if "all_sections" not in st.session_state:
    st.session_state.all_sections = []

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    if st.button("New case", icon=":material/add_comment:", type="primary", width="stretch"):
        st.session_state.messages = []
        st.session_state.all_sections = []
        st.session_state.pop("pending_question", None)
        st.session_state.session_id = uuid.uuid4().hex[:12]
        st.session_state.view = "chat"
        st.rerun()

    if st.session_state.messages:
        st.download_button(
            "Download case summary",
            data=build_case_markdown(st.session_state.messages),
            file_name=f"actwise_case_{st.session_state.session_id}.md",
            mime="text/markdown",
            icon=":material/download:",
            width="stretch",
        )

    c1, c2 = st.columns(2)
    c1.metric("Statutes", len(available_acts))
    c2.metric("Provisions", total_sections)

    selected_acts = st.multiselect(
        "Filter search by Act",
        options=available_acts,
        placeholder="All loaded Acts",
    )

    st.subheader("Statute library", anchor=False)
    if not available_acts:
        st.caption("No Acts embedded yet.")
    for act_name in available_acts:
        if st.button(
            act_name,
            key=f"act_btn_{act_name}",
            icon=":material/menu_book:",
            width="stretch",
        ):
            st.session_state.view = f"read_act::{act_name}"
            st.rerun()

    st.subheader("Quick tools", anchor=False)
    if st.button("IPC / CrPC → BNS table", icon=":material/swap_horiz:", width="stretch"):
        show_concordance_dialog()
    if st.button("Emergency helplines", icon=":material/sos:", width="stretch"):
        show_helplines_dialog()

    if LOGGING_OK:
        st.caption(
            "Questions and answers are saved to improve this tool. "
            "Avoid typing names, phone numbers, or personal details."
        )
    else:
        st.caption(
            "Conversations are not saved locally. Avoid entering personal details."
        )
    if THRESHOLD_SETTING_INVALID:
        st.warning("Invalid RELEVANCE_MAX_DISTANCE in config.py; using 0.46.")


# ---------------------------------------------------------------------------
# Message rendering helpers
# ---------------------------------------------------------------------------
def render_banners(msg):
    for flag in msg.get("emergency", []):
        st.error(guardrails.format_emergency_banner(flag), icon=":material/emergency:")


def render_extras(msg):
    if msg.get("unverified"):
        st.warning(
            "Couldn't verify these cited numbers against retrieved law text: "
            + ", ".join(msg["unverified"]) + ". Please cross-check against the statute.",
            icon=":material/warning:",
        )
    if msg.get("legacy"):
        mapping_str = "; ".join(
            f"{r['code']} {r['old']} → {r['new']} {r['section']}" for r in msg["legacy"]
        )
        st.caption(f":material/swap_horiz: Concordance applied: {mapping_str} (verify against official table)")

    if msg.get("sections"):
        best = msg.get("best_distance")
        if msg.get("direct_lookup"):
            label = f"Grounded in {len(msg['sections'])} provision(s) looked up directly"
        else:
            label = f"Grounded in {len(msg['sections'])} retrieved provisions"
            if best is not None:
                label += f" · cosine distance {best:.2f}"
        with st.expander(label, icon=":material/menu_book:"):
            for s in msg["sections"]:
                ch = f" · {s['chapter']}" if s.get("chapter") else ""
                with st.container(border=True):
                    st.markdown(f"**{s['act']} — {unit_label(s['act'])} {s['section']}**")
                    if ch:
                        st.caption(s["chapter"])
                    st.write(s["text"])

    if msg.get("interaction_id") and hasattr(st, "feedback"):
        key = f"fb_{msg['interaction_id']}"
        st.feedback(
            "thumbs",
            key=key,
            on_change=save_feedback,
            args=(msg["interaction_id"], key),
        )


def render_assistant(msg):
    render_banners(msg)
    st.markdown(msg["content"])
    render_extras(msg)


# ---------------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------------
with st.container():
    st.title("Act Wise", anchor=False)
    st.caption(
        "Plain-language legal guidance grounded in Indian statutes, with direct citations."
    )
    st.markdown(
        f":blue-badge[:material/gavel: {len(available_acts)} Statutes · {total_sections} Provisions] "
        ":green-badge[:material/verified: Citation-Verified RAG] "
        ":orange-badge[:material/info: Legal Information, Not Legal Advice]"
    )


# ---------------------------------------------------------------------------
# View 1: Statute Browser
# ---------------------------------------------------------------------------
if st.session_state.view.startswith("read_act::"):
    act_name = st.session_state.view.split("::", 1)[1]
    if st.button("Back to chat", icon=":material/arrow_back:"):
        st.session_state.view = "chat"
        st.rerun()

    st.header(act_name, anchor=False)
    sections = get_act_sections(collection, act_name)
    lbl = unit_label(act_name)

    chapters = ["All chapters"] + list(
        dict.fromkeys(s["chapter"] for s in sections if s.get("chapter"))
    )
    fcol1, fcol2 = st.columns([1, 1])
    selected_chapter = fcol1.selectbox("Chapter / Part", options=chapters)
    filter_q = fcol2.text_input(
        f"Search {lbl.lower()}s",
        placeholder=f"e.g. 103, bail, refund, {lbl.lower()} 21",
    ).strip().lower()

    if selected_chapter != "All chapters":
        sections = [s for s in sections if s.get("chapter") == selected_chapter]
    if filter_q:
        sections = [
            s for s in sections
            if filter_q in s["section"].lower()
            or filter_q in s["chapter"].lower()
            or filter_q in s["text"].lower()
        ]

    st.caption(f"Showing {len(sections)} {lbl.lower()}(s)")
    current_chapter = None
    for s in sections:
        if s["chapter"] and s["chapter"] != current_chapter:
            current_chapter = s["chapter"]
            st.subheader(current_chapter, anchor=False)
        with st.expander(f"{lbl} {s['section']}"):
            st.write(s["text"])
            if st.button(
                f"Ask Act Wise about {lbl} {s['section']}",
                key=f"ask_{act_name}_{s['section']}",
                icon=":material/chat:",
            ):
                st.session_state.pending_question = f"Explain {lbl} {s['section']} of {act_name} in plain language."
                st.session_state.view = "chat"
                st.rerun()


# ---------------------------------------------------------------------------
# View 2: Chat Interface
# ---------------------------------------------------------------------------
else:
    typed = st.chat_input(
        "Describe your situation or ask about a section (e.g. IPC 420, Article 21)...",
        submit_mode="stop",
    )
    question = typed or st.session_state.pop("pending_question", None)

    if not st.session_state.messages and not question:
        with st.container(border=True):
            st.subheader("How can I help you today?", anchor=False)
            st.write(
                "Describe what happened in plain words—or ask directly about a section or article. "
                "You will receive actionable **Do's**, **Don'ts**, timelines, and grounded statutory citations."
            )

        st.caption("Try a quick question")
        selected_chip = st.pills(
            "Quick questions",
            options=list(QUICK_CHIPS.keys()),
            label_visibility="collapsed",
        )
        if selected_chip:
            st.session_state.pending_question = QUICK_CHIPS[selected_chip]
            st.rerun()

        st.caption("Covered Indian statutes")
        for row_start in range(0, len(STATUTE_CARDS), 2):
            cols = st.columns(2)
            for idx, card in enumerate(STATUTE_CARDS[row_start : row_start + 2]):
                with cols[idx].container(border=True, height="stretch"):
                    st.markdown(f"**{card['icon']} {card['title']}**")
                    st.caption(card["summary"])
                    if st.button(
                        "Try example",
                        key=f"card_btn_{row_start + idx}",
                        icon=":material/play_arrow:",
                        width="stretch",
                    ):
                        st.session_state.pending_question = card["example"]
                        st.rerun()

    for msg in st.session_state.messages:
        if msg["role"] == "assistant":
            with st.chat_message("assistant", avatar=BOT_AVATAR):
                render_assistant(msg)
        else:
            with st.chat_message("user"):
                st.markdown(msg["content"])

    if question:
        is_first_turn = len(st.session_state.messages) == 0
        prior_history = list(st.session_state.messages)
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant", avatar=BOT_AVATAR):
            emergency = guardrails.detect_emergency(question)
            is_crisis = any(f.get("is_crisis") for f in emergency)

            if is_crisis:
                render_banners({"emergency": emergency})
                answer = (
                    "Please reach out right now to someone who can support you — "
                    "**112** (Emergency) or **14416** (Tele-MANAS 24/7 free mental health support). "
                    "You do not have to handle this alone."
                )
                st.markdown(answer)
                sections, shown_sections, best, in_scope, legacy, direct = [], [], None, True, [], []
                unverified, latency_ms = [], 0
            else:
                with st.status(":shimmer[Searching statutes & checking references...]", type="compact") as status:
                    with st.status("Checking safety & legacy references", type="step"):
                        legacy = guardrails.find_legacy_references(question)
                        extra_aliases = getattr(config, "ACT_ALIASES", None)
                        search_acts = selected_acts or available_acts
                        pairs = guardrails.find_direct_section_refs(
                            question, search_acts, extra_aliases
                        )
                        for r in legacy:
                            act = guardrails.resolve_act(r["new"], available_acts, extra_aliases)
                            if act:
                                pairs.append({"act": act, "number": r["section"], "explicit": True})
                        if legacy:
                            st.caption(
                                "Mapped: "
                                + ", ".join(f"{r['code']} {r['old']} → {r['new']} {r['section']}" for r in legacy)
                            )
                        else:
                            st.caption("No legacy IPC/CrPC references detected.")

                    with st.status("Retrieving & reranking relevant provisions", type="step"):
                        direct, missing = lookup_sections(collection, pairs) if pairs else ([], [])
                        missing_explicit = [p for p in missing if p["explicit"]]
                        not_found_message = (
                            guardrails.section_not_found_message(missing_explicit)
                            if (missing_explicit and not direct) else None
                        )

                        if direct:
                            sections, best, in_scope = direct, 0.0, True
                            st.caption(f"Direct lookup matched {len(direct)} provision(s).")
                        else:
                            search_query = question
                            if not is_first_turn:
                                search_query = rewrite_followup_query(prior_history, question)
                            hint = guardrails.legacy_query_hint(legacy)
                            sections = retrieve_sections(
                                f"{search_query} {hint}".strip(),
                                model=model,
                                collection=collection,
                                reranker=reranker,
                                act_filter=selected_acts or None,
                            )
                            best = guardrails.best_distance(sections)
                            in_scope = guardrails.is_in_scope(sections, RELEVANCE_MAX_DISTANCE)
                            st.caption(
                                ", ".join(
                                    f"{unit_label(s['act'])} {s['section']} ({s['act'].split(',')[0]})"
                                    for s in sections
                                ) or "No matches found."
                            )

                    status_label = (
                        f"Matched {len(sections)} provisions"
                        if (in_scope and not not_found_message)
                        else "No in-scope provisions found"
                    )
                    status.update(label=status_label, state="complete")

                render_banners({"emergency": emergency})

                unverified, latency_ms = [], 0
                if not_found_message:
                    answer = not_found_message
                    shown_sections = []
                    st.markdown(answer)
                elif not in_scope:
                    answer = guardrails.out_of_scope_message(search_acts)
                    shown_sections = []
                    st.markdown(answer)
                else:
                    shown_sections = sections
                    seen_keys = {(s["act"], str(s["section"])) for s in st.session_state.all_sections}
                    for s in sections:
                        k = (s["act"], str(s["section"]))
                        if k not in seen_keys:
                            seen_keys.add(k)
                            st.session_state.all_sections.append(s)

                    llm_messages = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages[:-1]
                    ]
                    llm_messages.append({
                        "role": "user",
                        "content": build_user_turn(
                            question,
                            build_context_block(sections),
                            guardrails.legacy_context_note(legacy)
                            + guardrails.direct_lookup_note(direct, missing_explicit),
                        ),
                    })

                    thinking = st.empty()
                    thinking.caption(":shimmer[Drafting grounded response…]")
                    buffer = []

                    def captured():
                        first = True
                        for piece in ask_llm_stream(llm_messages):
                            if first:
                                thinking.empty()
                                first = False
                            buffer.append(piece)
                            yield piece

                    started = time.time()
                    try:
                        st.write_stream(smooth(captured(), STREAM_DELAY))
                        answer = "".join(buffer)
                        unverified = guardrails.verify_citations(
                            answer, st.session_state.all_sections
                        )["unverified"]
                    except Exception as e:
                        thinking.empty()
                        partial = "".join(buffer)
                        note = f"*Something went wrong while writing the answer: {e}*"
                        st.markdown(note)
                        answer = (partial + "\n\n" if partial else "") + note
                    latency_ms = int((time.time() - started) * 1000)

            interaction_id = None
            if LOGGING_OK:
                try:
                    interaction_id = storage.log_interaction(
                        st.session_state.session_id, question, answer, sections,
                        best, in_scope, config.LLM_MODEL_NAME, latency_ms,
                        unverified, [f["key"] for f in emergency],
                    )
                except Exception:
                    pass

            msg = {
                "role": "assistant",
                "content": answer,
                "sections": shown_sections,
                "best_distance": best,
                "emergency": emergency,
                "unverified": unverified,
                "legacy": legacy,
                "interaction_id": interaction_id,
                "direct_lookup": bool(direct),
            }
            render_extras(msg)

        st.session_state.messages.append(msg)
