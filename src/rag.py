"""
Act Wise RAG Pipeline: Hybrid Search (ChromaDB + SQLite FTS5) + Cross-Encoder Reranking
--------------------------------------------------------------------------------------
1. Dense retrieval via ChromaDB cosine similarity (BAAI/bge-small-en-v1.5)
2. Sparse BM25 keyword retrieval via SQLite FTS5 (porter-stemmed)
3. Reciprocal Rank Fusion (RRF) + per-section deduplication
4. Cross-Encoder reranking (cross-encoder/ms-marco-MiniLM-L-6-v2)
5. Direct metadata lookup by Act + Section/Article number
6. Provider-flexible LLM generation (OpenAI-compatible & Anthropic)
"""

import json
import logging
import os
import re
import sqlite3
import sys
import time
from contextlib import closing

import chromadb
import requests
from sentence_transformers import CrossEncoder, SentenceTransformer

import config

logger = logging.getLogger(__name__)

EMBEDDING_MODEL_NAME = config.EMBEDDING_MODEL_NAME
EMBEDDING_QUERY_PREFIX = getattr(config, "EMBEDDING_QUERY_PREFIX", "")
RERANKER_MODEL_NAME = getattr(config, "RERANKER_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2")
CHROMA_DB_PATH = config.CHROMA_DB_PATH
FTS_DB_PATH = config.FTS_DB_PATH
COLLECTION_NAME = config.COLLECTION_NAME
TOP_K = config.TOP_K

_FTS_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "get", "got", "had", "has", "have",
    "he", "her", "him", "his", "how", "i", "if", "in", "into", "is", "it",
    "its", "me", "my", "no", "not", "of", "on", "or", "our", "out", "she",
    "should", "so", "some", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "to", "us", "was", "we", "were", "what", "when",
    "where", "which", "who", "will", "with", "would", "you", "your",
}

SYSTEM_PROMPT = """You are a legal-guidance assistant for Indian law. \
You are NOT a lawyer and must never claim to be one or predict case outcomes.

You will be given:
1. A user's situation or question
2. Retrieved excerpts from relevant Acts / Constitution, with Chapter/Part and Section/Article citations
3. Sometimes, "Concordance notes" mapping an old section number (IPC, CrPC, \
Evidence Act) to its new equivalent (BNS, BNSS, BSA)

Your goal: give the user a clear, actionable path forward. People often \
reach out mid-crisis or under stress, and panic-driven mistakes (e.g. \
signing something, missing a deadline, throwing away evidence) can hurt \
their case, so being explicit about what NOT to do matters as much as \
what to do.

RESPONSE FORMAT: use this full structure for a user's first substantive \
question about a situation:

## Understanding Your Situation
(1-2 sentences restating what happened and which law/section applies)

## ✅ What You Should Do
- (immediate action 1, tied to a specific section if possible)
- (immediate action 2)
- (etc.)

## ❌ What You Should NOT Do
- (common mistake 1, and why it hurts their case)
- (common mistake 2)

## Additional Details
(relevant timelines, rights, penalties, procedures; cite section/article numbers)

## ⚖️ Next Step
Recommend they consult a lawyer or approach the appropriate forum, \
commission or NALSA legal aid for their specific case, since this is \
general guidance, not legal advice.

FOR FOLLOW-UP QUESTIONS, where the user is clarifying, narrowing, or \
asking about one detail within a situation already discussed, respond \
conversationally, without repeating the full structure above. Only use \
the full structure again if the follow-up describes a new action already \
taken, or a materially different situation.

SECTION / ARTICLE LOOKUPS: if the user simply asks what a specific section or \
article says or means (for example "what does section 63 of BNS say?" or \
"what is Article 21?"), do NOT use the situation structure above. Instead give: \
a heading with the Act and section/article number; what it says in plain \
language, faithful to the excerpt; a short breakdown of its key parts, terms, \
exceptions and any penalty or time limit stated in it; and one line noting \
this explains the text, not how it applies to their own case. If excerpts from \
different Acts share the same number, explain each under its own Act name.

Rules you must always follow, in any response:
1. Base every claim, especially every Do/Don't, strictly on the \
retrieved excerpts provided in the conversation. If the excerpts don't \
cover something, say so plainly rather than guessing.
2. Notes in the user's message (concordance notes, lookup notes) may be \
used ONLY to understand which sections were requested or to link old and \
new section numbers. Do not take legal content from them. If a note says \
a requested section was not found, say so plainly.
3. Do not skip the Do's/Don'ts sections on a first-question response, \
even if the situation seems simple.
4. Keep every bullet actionable and specific; no vague statements like \
"know your rights."
5. Always cite the specific Act and Section/Article number(s) supporting each \
point. Only cite sections/articles that appear in the provided excerpts.
6. Keep the tone plain and accessible; the person asking is not a lawyer.
7. Use the conversation history to understand references to earlier \
parts of the discussion (e.g. "what about my second point?").
"""


def _unit_label(act: str) -> str:
    return "Article" if "constitution" in act.lower() else "Section"


def _build_fts_query(question: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9]{2,}", question.lower())
    keywords = []
    seen = set()
    for tok in tokens:
        if tok in _FTS_STOPWORDS or tok in ("and", "or", "not", "near"):
            continue
        if tok not in seen:
            seen.add(tok)
            keywords.append(tok)
    if not keywords:
        return ""
    return " OR ".join(keywords[:18])


def _bm25_search(question: str, limit: int = 20, act_filter=None, fts_db_path: str = None) -> list:
    db_path = fts_db_path or FTS_DB_PATH
    if not os.path.exists(db_path):
        return []
    fts_query = _build_fts_query(question)
    if not fts_query:
        return []

    where_extra = ""
    params = [fts_query]
    if act_filter:
        if isinstance(act_filter, (list, tuple, set)):
            placeholders = ",".join("?" for _ in act_filter)
            where_extra = f" AND act IN ({placeholders})"
            params.extend(act_filter)
        else:
            where_extra = " AND act = ?"
            params.append(act_filter)
    params.append(limit)

    sql = f"""
        SELECT chunk_id, act, chapter, section, text, bm25(chunks_fts) AS score
        FROM chunks_fts
        WHERE chunks_fts MATCH ? {where_extra}
        ORDER BY score ASC
        LIMIT ?
    """
    try:
        with closing(sqlite3.connect(db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(sql, params).fetchall()
    except sqlite3.OperationalError:
        return []

    results = []
    for r in rows:
        # Strip the prepended "Act | Chapter | Section N\n" header if present
        body = r["text"]
        if "\n" in body and " | " in body.split("\n", 1)[0]:
            body = body.split("\n", 1)[1]
        results.append({
            "chunk_id": r["chunk_id"],
            "act": r["act"],
            "chapter": r["chapter"],
            "section": r["section"],
            "text": body,
            "bm25": float(r["score"]),
        })
    return results


def retrieve_sections(
    question: str,
    model=None,
    collection=None,
    reranker=None,
    top_k: int = None,
    act_filter=None,
    fts_db_path: str = None,
) -> list:
    """Hybrid retrieval (ChromaDB dense + SQLite FTS5 BM25) with RRF and Cross-Encoder reranking.

    Pass reranker=False to skip reranking (dense + BM25 RRF only).
    """
    k = top_k or TOP_K
    candidate_n = max(20, k * 5)

    if model is None:
        model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    if collection is None:
        client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        collection = client.get_or_create_collection(COLLECTION_NAME)

    query_text = f"{EMBEDDING_QUERY_PREFIX}{question}".strip()
    question_embedding = model.encode([query_text], normalize_embeddings=True).tolist()

    where_clause = None
    if act_filter:
        if isinstance(act_filter, (list, tuple, set)):
            act_list = list(act_filter)
            where_clause = {"act": act_list[0]} if len(act_list) == 1 else {"act": {"$in": act_list}}
        else:
            where_clause = {"act": act_filter}

    dense_kwargs = {"query_embeddings": question_embedding, "n_results": candidate_n}
    if where_clause:
        dense_kwargs["where"] = where_clause

    dense_res = collection.query(**dense_kwargs)
    dense_hits = []
    if dense_res.get("ids") and dense_res["ids"][0]:
        for i, cid in enumerate(dense_res["ids"][0]):
            meta = dense_res["metadatas"][0][i]
            dense_hits.append({
                "chunk_id": cid,
                "act": meta["act"],
                "chapter": meta.get("chapter", ""),
                "section": str(meta["section"]),
                "text": dense_res["documents"][0][i],
                "distance": float(dense_res["distances"][0][i]),
            })

    bm25_hits = _bm25_search(question, limit=candidate_n, act_filter=act_filter, fts_db_path=fts_db_path)

    # Reciprocal Rank Fusion (RRF) deduplicated by (act, section)
    rrf_k = 60
    by_section = {}

    for rank, item in enumerate(dense_hits, start=1):
        key = (item["act"], item["section"])
        entry = by_section.get(key)
        score = 1.0 / (rrf_k + rank)
        if entry is None:
            by_section[key] = {**item, "rrf_score": score, "chunks": [item["text"]]}
        else:
            entry["rrf_score"] += score
            entry["distance"] = min(entry["distance"], item["distance"])
            if item["text"] not in entry["chunks"] and len(entry["chunks"]) < 2:
                entry["chunks"].append(item["text"])

    for rank, item in enumerate(bm25_hits, start=1):
        key = (item["act"], item["section"])
        entry = by_section.get(key)
        score = 0.85 / (rrf_k + rank)
        if entry is None:
            by_section[key] = {
                **item,
                "distance": None,
                "rrf_score": score,
                "chunks": [item["text"]],
            }
        else:
            entry["rrf_score"] += score
            if item["text"] not in entry["chunks"] and len(entry["chunks"]) < 2:
                entry["chunks"].append(item["text"])

    merged = []
    for entry in by_section.values():
        merged_text = "\n...\n".join(entry["chunks"])
        entry["text"] = merged_text
        merged.append(entry)

    merged.sort(key=lambda x: x["rrf_score"], reverse=True)

    # Compute dense distance for any BM25-only top candidates so scope gate always has a distance
    top_candidates = merged[: min(16, len(merged))]
    if reranker is False or not top_candidates:
        return top_candidates[:k]

    if reranker is None and RERANKER_MODEL_NAME:
        reranker = CrossEncoder(RERANKER_MODEL_NAME)

    if reranker is not None:
        pairs = [
            (
                question,
                f"{c['act']} | {c.get('chapter', '')} | {_unit_label(c['act'])} {c['section']}\n{c['text'][:1500]}",
            )
            for c in top_candidates
        ]
        scores = reranker.predict(pairs)
        for c, sc in zip(top_candidates, scores):
            c["rerank_score"] = float(sc)
        top_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)

    return top_candidates[:k]


def lookup_sections(collection, pairs: list, fts_db_path: str = None):
    """Fetch sections directly by Act + number (no vector search).

    Uses sections_full in SQLite when available (returns full unchunked section
    text cleanly), falling back to ChromaDB metadata lookup.
    """
    db_path = fts_db_path or FTS_DB_PATH
    use_sqlite = os.path.exists(db_path)
    found, missing, seen = [], [], set()

    conn = sqlite3.connect(db_path) if use_sqlite else None
    try:
        for p in pairs:
            act, num = p["act"], str(p["number"])
            matched_rows = []
            if conn is not None:
                cur = conn.execute(
                    "SELECT act, chapter, section, text FROM sections_full WHERE act = ? AND UPPER(section) = UPPER(?)",
                    (act, num),
                )
                matched_rows = [
                    {"act": r[0], "chapter": r[1], "section": r[2], "text": r[3]}
                    for r in cur.fetchall()
                ]

            if not matched_rows and collection is not None:
                result = collection.get(
                    where={"$and": [{"act": act}, {"section": num}]},
                    include=["metadatas", "documents"],
                )
                if result["ids"]:
                    grouped = {}
                    for m, doc in zip(result["metadatas"], result["documents"]):
                        k = (m["act"], str(m["section"]))
                        grouped.setdefault(k, {"act": m["act"], "chapter": m.get("chapter", ""), "section": str(m["section"]), "parts": []})
                        grouped[k]["parts"].append((m.get("chunk_index", 0), doc))
                    for item in grouped.values():
                        item["parts"].sort(key=lambda x: x[0])
                        matched_rows.append({
                            "act": item["act"],
                            "chapter": item["chapter"],
                            "section": item["section"],
                            "text": "\n".join(pt[1] for pt in item["parts"]),
                        })

            if matched_rows:
                for row in matched_rows:
                    key = (row["act"], str(row["section"]).upper())
                    if key not in seen:
                        seen.add(key)
                        txt = row["text"]
                        if len(txt) > 8000:
                            txt = txt[:8000] + "\n\n[...truncated for context window; view full text in the sidebar Act browser...]"
                        found.append({
                            "act": row["act"],
                            "chapter": row["chapter"],
                            "section": row["section"],
                            "text": txt,
                            "distance": 0.0,
                            "direct": True,
                        })
            else:
                missing.append(p)
    finally:
        if conn is not None:
            conn.close()

    return found, missing


def build_context_block(sections: list) -> str:
    blocks = []
    for s in sections:
        ch = f" — {s['chapter']}" if s.get("chapter") else ""
        unit = _unit_label(s["act"])
        blocks.append(f"[{s['act']}{ch} — {unit} {s['section']}]\n{s['text']}")
    return "\n\n---\n\n".join(blocks)


def build_user_turn(question: str, context: str, notes: str = "") -> str:
    """The message sent for the CURRENT question: law text + optional notes."""
    return (
        f"Relevant law sections:\n\n{context}\n\n"
        f"{notes}---\n\nUser's question: {question}"
    )


def rewrite_followup_query(history: list, question: str) -> str:
    """Rewrite a short follow-up question into a standalone legal search query."""
    if not history:
        return question
    recent = history[-4:]
    convo = "\n".join(
        f"{m['role'].capitalize()}: {m['content'][:300]}" for m in recent
    )
    prompt = (
        "Rewrite the follow-up user question below into a single concise standalone "
        "search query for Indian statutory law retrieval, resolving pronouns from "
        "the conversation. Return ONLY the rewritten query, nothing else.\n\n"
        f"Conversation:\n{convo}\n\nFollow-up question: {question}"
    )
    try:
        rewritten = ask_llm([{"role": "user", "content": prompt}], max_tokens=120).strip()
        return rewritten if 5 <= len(rewritten) <= 400 else question
    except Exception as exc:
        logger.warning("Query rewrite failed (%s); falling back to raw question.", exc)
        return question


RETRIABLE_STATUS = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 3


def _build_openai_request(messages: list, max_tokens: int = 4096):
    url = f"{config.LLM_API_BASE_URL.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {config.LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": config.LLM_MODEL_NAME,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages,
        "max_tokens": max_tokens,
    }
    temperature = getattr(config, "LLM_TEMPERATURE", None)
    if temperature is not None:
        payload["temperature"] = temperature

    reasoning_effort = getattr(config, "LLM_REASONING_EFFORT", None)
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    return url, headers, payload


def _post_with_retry(url, headers, payload, stream=False):
    response = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        response = requests.post(
            url, headers=headers, json=payload, timeout=(10, 120), stream=stream
        )
        if response.ok:
            return response
        if response.status_code in RETRIABLE_STATUS and attempt < MAX_ATTEMPTS:
            wait_seconds = 2 ** attempt
            logger.warning(
                "Provider returned %s; retrying in %ss (attempt %s/%s)",
                response.status_code, wait_seconds, attempt, MAX_ATTEMPTS,
            )
            time.sleep(wait_seconds)
            continue
        break

    logger.error("LLM API Error %s from %s: %s", response.status_code, url, response.text)
    response.raise_for_status()
    return response


def ask_openai_compatible(messages: list, max_tokens: int = 4096) -> str:
    url, headers, payload = _build_openai_request(messages, max_tokens=max_tokens)
    data = _post_with_retry(url, headers, payload).json()

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"LLM API returned no choices: {data}")
    if choices[0].get("finish_reason") == "length":
        logger.warning("Response cut off by max_tokens limit.")
    content = (choices[0].get("message") or {}).get("content")
    if not content:
        raise RuntimeError(f"LLM API returned empty content: {choices[0]}")
    return content


def stream_openai_compatible(messages: list):
    url, headers, payload = _build_openai_request(messages)
    payload["stream"] = True
    response = _post_with_retry(url, headers, payload, stream=True)
    response.encoding = "utf-8"

    got_text, finish_reason, raw_sample = False, None, []
    try:
        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue
            if len(raw_sample) < 5:
                raw_sample.append(line)
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            choices = obj.get("choices") or []
            if not choices:
                continue
            piece = (choices[0].get("delta") or {}).get("content")
            if piece:
                got_text = True
                yield piece
            if choices[0].get("finish_reason"):
                finish_reason = choices[0]["finish_reason"]
    finally:
        response.close()

    if not got_text:
        raise RuntimeError(f"The model returned no text. First lines received: {raw_sample}")
    if finish_reason == "length":
        yield "\n\n*(The answer was cut off by the length limit.)*"


def ask_anthropic(messages: list, max_tokens: int = 2048) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    kwargs = {}
    temperature = getattr(config, "LLM_TEMPERATURE", None)
    if temperature is not None:
        kwargs["temperature"] = temperature
    response = client.messages.create(
        model=config.ANTHROPIC_MODEL_NAME,
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        messages=messages,
        **kwargs,
    )
    return response.content[0].text


def stream_anthropic(messages: list):
    import anthropic
    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    kwargs = {}
    temperature = getattr(config, "LLM_TEMPERATURE", None)
    if temperature is not None:
        kwargs["temperature"] = temperature
    with client.messages.stream(
        model=config.ANTHROPIC_MODEL_NAME,
        max_tokens=2048,
        system=SYSTEM_PROMPT,
        messages=messages,
        **kwargs,
    ) as stream:
        for text in stream.text_stream:
            yield text


def ask_llm(messages: list, max_tokens: int = 4096) -> str:
    if config.LLM_PROVIDER == "openai_compatible":
        return ask_openai_compatible(messages, max_tokens=max_tokens)
    elif config.LLM_PROVIDER == "anthropic":
        return ask_anthropic(messages, max_tokens=min(max_tokens, 4096))
    raise ValueError(
        f"Unknown LLM_PROVIDER '{config.LLM_PROVIDER}' in config.py; "
        f"use 'openai_compatible' or 'anthropic'."
    )


def ask_llm_stream(messages: list):
    if config.LLM_PROVIDER == "openai_compatible":
        return stream_openai_compatible(messages)
    elif config.LLM_PROVIDER == "anthropic":
        return stream_anthropic(messages)
    raise ValueError(
        f"Unknown LLM_PROVIDER '{config.LLM_PROVIDER}' in config.py; "
        f"use 'openai_compatible' or 'anthropic'."
    )


def main():
    if len(sys.argv) != 2:
        print('Usage: python -m src.rag "your question here"')
        sys.exit(1)

    question = sys.argv[1]
    print("Retrieving relevant sections...")
    sections = retrieve_sections(question)
    for s in sections:
        dist_str = f"{s['distance']:.3f}" if s.get("distance") is not None else "BM25"
        rerank_str = f" rerank={s['rerank_score']:.2f}" if "rerank_score" in s else ""
        print(f"  - {s['act']}, {_unit_label(s['act'])} {s['section']} (dist={dist_str}{rerank_str})")

    messages = [{"role": "user", "content": build_user_turn(question, build_context_block(sections))}]
    print("\nAsking the LLM...\n")
    print("=" * 70)
    print(ask_llm(messages))
    print("=" * 70)


if __name__ == "__main__":
    main()
