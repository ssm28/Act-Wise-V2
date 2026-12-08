"""
Chunk, embed, and index statute sections into ChromaDB (cosine) + SQLite FTS5.

Improvements over v1:
  - Uses BAAI/bge-small-en-v1.5 (512-token context, free & lightweight).
  - Splits long sections (>1,100 chars) along clause/sub-section boundaries
    with overlap so no definitions or provisos get silently truncated.
  - Prepends "{Act} | {Chapter} | {Section/Article}" context to every chunk.
  - Builds a paired SQLite FTS5 BM25 index (data/law_fts.sqlite3) + full-section
    table for hybrid retrieval and exact lookups.

Usage:
    python scripts/embed_and_store.py --rebuild data/processed/*.json
    python scripts/embed_and_store.py data/processed/bns_2023.json
"""

import argparse
import glob
import json
import re
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config

MAX_CHUNK_CHARS = 1000
CHUNK_OVERLAP_CHARS = 150
CLAUSE_SPLIT_RE = re.compile(
    r"\n(?=(?:\(\d+\)|\([a-z]{1,3}\)|Explanation|Illustration|Provided that)\b)"
)


def make_chunk_id(act: str, section: str, chunk_idx: int) -> str:
    act_slug = re.sub(r"[^a-z0-9]+", "_", act.lower()).strip("_")
    sec_slug = re.sub(r"[^a-z0-9]+", "_", str(section).lower()).strip("_")
    return f"{act_slug}_sec_{sec_slug}_c{chunk_idx}"


def _window_split(text: str, max_chars: int = MAX_CHUNK_CHARS, overlap: int = CHUNK_OVERLAP_CHARS) -> list:
    """Split an oversized block on sentence/space boundaries with overlap."""
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            cut = max(text.rfind(". ", start + max_chars // 2, end),
                      text.rfind("; ", start + max_chars // 2, end),
                      text.rfind(" ", start + max_chars // 2, end))
            if cut > start:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list:
    """Split long statute sections along clause boundaries, keeping short ones whole."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    parts = [p.strip() for p in CLAUSE_SPLIT_RE.split(text) if p.strip()]
    if len(parts) <= 1:
        return _window_split(text, max_chars=max_chars)

    chunks = []
    buf = ""
    for part in parts:
        if len(part) > max_chars:
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.extend(_window_split(part, max_chars=max_chars))
            continue

        candidate = f"{buf}\n{part}" if buf else part
        if len(candidate) <= max_chars:
            buf = candidate
        else:
            if buf:
                chunks.append(buf)
            buf = part
    if buf:
        chunks.append(buf)
    return chunks


def unit_label(act: str) -> str:
    return "Article" if "constitution" in act.lower() else "Section"


def format_embed_text(act: str, chapter: str, section: str, body: str) -> str:
    ch = f" | {chapter}" if chapter else ""
    return f"{act}{ch} | {unit_label(act)} {section}\n{body}"


def init_fts_db(db_path: str, reset: bool = False):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn:
        if reset:
            conn.execute("DROP TABLE IF EXISTS chunks_fts")
            conn.execute("DROP TABLE IF EXISTS sections_full")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sections_full (
                act TEXT NOT NULL,
                chapter TEXT NOT NULL,
                section TEXT NOT NULL,
                text TEXT NOT NULL,
                PRIMARY KEY (act, section)
            )
        """)
        conn.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                act,
                chapter,
                section,
                text,
                tokenize='porter unicode61'
            )
        """)
        conn.commit()


def main():
    parser = argparse.ArgumentParser(description="Chunk, embed, and index statute JSONs.")
    parser.add_argument("json_paths", nargs="+", help="Processed JSON file(s) (globs supported).")
    parser.add_argument("--rebuild", action="store_true",
                        help="Wipe and rebuild ChromaDB collection and SQLite FTS5 index from scratch.")
    args = parser.parse_args()

    resolved_paths = []
    for pat in args.json_paths:
        matches = sorted(glob.glob(pat))
        resolved_paths.extend(matches if matches else [pat])

    records = []
    for jp in resolved_paths:
        with open(jp, "r", encoding="utf-8") as f:
            loaded = json.load(f)
            records.extend(loaded)
            print(f"Loaded {len(loaded)} sections from {jp}")

    seen_sec = set()
    chunk_ids, embed_texts, raw_chunks, metadatas, full_rows = [], [], [], [], []
    for r in records:
        act = str(r["act"]).strip()
        chapter = str(r.get("chapter") or "").strip()
        section = str(r["section"]).strip()
        text = str(r["text"]).strip()
        if not text:
            continue

        sec_key = (act, section)
        if sec_key in seen_sec:
            raise SystemExit(f"Duplicate (act, section) found: {sec_key}")
        seen_sec.add(sec_key)
        full_rows.append((act, chapter, section, text))

        pieces = chunk_text(text)
        for idx, piece in enumerate(pieces):
            cid = make_chunk_id(act, section, idx)
            chunk_ids.append(cid)
            raw_chunks.append(piece)
            embed_texts.append(format_embed_text(act, chapter, section, piece))
            metadatas.append({
                "act": act,
                "chapter": chapter,
                "section": section,
                "chunk_index": idx,
                "total_chunks": len(pieces),
            })

    dupes = [k for k, v in Counter(chunk_ids).items() if v > 1]
    if dupes:
        raise SystemExit(f"Duplicate chunk IDs: {dupes[:10]}")

    print(f"Prepared {len(chunk_ids)} chunks from {len(full_rows)} sections.")
    print(f"Loading embedding model '{config.EMBEDDING_MODEL_NAME}'...")
    model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    embeddings = model.encode(embed_texts, show_progress_bar=True, normalize_embeddings=True).tolist()

    client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
    if args.rebuild:
        try:
            client.delete_collection(config.COLLECTION_NAME)
            print(f"Deleted existing collection '{config.COLLECTION_NAME}'.")
        except Exception:
            pass
    collection = client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    batch_size = 500
    for i in range(0, len(chunk_ids), batch_size):
        collection.upsert(
            ids=chunk_ids[i:i + batch_size],
            embeddings=embeddings[i:i + batch_size],
            documents=raw_chunks[i:i + batch_size],
            metadatas=metadatas[i:i + batch_size],
        )

    init_fts_db(config.FTS_DB_PATH, reset=args.rebuild)
    with closing(sqlite3.connect(config.FTS_DB_PATH)) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO sections_full (act, chapter, section, text) VALUES (?, ?, ?, ?)",
            full_rows,
        )
        if not args.rebuild:
            acts_present = list({r[0] for r in full_rows})
            for act in acts_present:
                conn.execute("DELETE FROM chunks_fts WHERE act = ?", (act,))
        conn.executemany(
            "INSERT INTO chunks_fts (chunk_id, act, chapter, section, text) VALUES (?, ?, ?, ?, ?)",
            [
                (cid, m["act"], m["chapter"], m["section"], etxt)
                for cid, m, etxt in zip(chunk_ids, metadatas, embed_texts)
            ],
        )
        conn.commit()

    print(f"ChromaDB '{config.COLLECTION_NAME}' count: {collection.count()}")
    print(f"SQLite FTS5 index written to {config.FTS_DB_PATH}")


if __name__ == "__main__":
    main()
