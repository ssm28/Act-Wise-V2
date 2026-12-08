"""Central configuration for Act Wise.

Safe to commit — contains no real secrets. Local overrides live in
local_secrets.py (gitignored), and Streamlit Cloud overrides come from
st.secrets in app.py.
"""

from pathlib import Path

# ---- Paths (anchored to project root so scripts work from any CWD) ----
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_PDFS_DIR = DATA_DIR / "raw_pdfs"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
LEGACY_MAP_PATH = DATA_DIR / "legacy_law_map.json"
ASSETS_DIR = BASE_DIR / "assets"

CHROMA_DB_PATH = str(BASE_DIR / "chroma_db")
COLLECTION_NAME = "law_sections"
FTS_DB_PATH = str(DATA_DIR / "law_fts.sqlite3")
LOG_DB_PATH = str(BASE_DIR / "lawbot_logs.db")

# ---- Retrieval & Reranking ----
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K = 4

# Calibrated via tests/calibrate_threshold.py (cosine distance on bge-small-en-v1.5)
RELEVANCE_MAX_DISTANCE = 0.46

# ---- LLM Configuration ----
LLM_PROVIDER = "openai_compatible"
LLM_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
LLM_API_KEY = "placeholder-set-your-real-key-in-local_secrets.py"
LLM_MODEL_NAME = "gemini-3.6-flash"
LLM_TEMPERATURE = None
LLM_REASONING_EFFORT = "low"

# --- Settings used when LLM_PROVIDER = "anthropic" ---
ANTHROPIC_API_KEY = "placeholder-set-your-real-key-in-local_secrets.py"
ANTHROPIC_MODEL_NAME = "claude-haiku-4-5-20251001"

# --- Optional UI / Logging Settings ---
LOG_INTERACTIONS = False
STREAM_SMOOTHING_SECONDS = 0.01

# Optional extra aliases for direct section lookups
ACT_ALIASES = {
    "Consumer Protection Act, 2019": ["cpa", "consumer protection", "cp act"],
    "Bharatiya Nyaya Sanhita, 2023": ["bns", "nyaya sanhita"],
    "Bharatiya Nagarik Suraksha Sanhita, 2023": ["bnss", "nagarik suraksha sanhita"],
    "Constitution of India": ["constitution", "coi"],
}

# Load local overrides if present (absent on Streamlit Cloud)
try:
    from local_secrets import *  # noqa: F401,F403
except ImportError:
    pass
