# Act Wise ⚖️

**Act Wise** is a Retrieval-Augmented Generation (RAG) legal-guidance web application designed to provide clear, citation-grounded answers to questions on Indian statutes.

Access the live Streamlit app here: https://actwise.streamlit.app/

> **Disclaimer:** Act Wise provides general legal information, not legal advice.

## 🚀 Key Features

* **Hybrid Legal Retrieval + Reranking:** Combines semantic vector search (ChromaDB) with exact keyword matching and cross-encoder reranking, plus direct section/article lookup.
* **Old-to-New Statute Concordance:** Maps legacy references (`IPC`, `CrPC`, `Indian Evidence Act`) to modern equivalents (`BNS`, `BNSS`, `BSA`) via `data/legacy_law_map.json`.
* **Safety & Verification Guardrails:** Emergency helpline banners, out-of-scope relevance gating, and automated citation verification against retrieved texts.
* **Multi-Turn Chat & Act Browser:** Contextual follow-up support and a sidebar statute browser.

## 🛠️ Tech Stack

* **Frontend:** Streamlit
* **LLM:** Provider-flexible via `config.py` (Gemini / Groq / OpenRouter / Ollama / Anthropic)
* **Embeddings & Reranker:** Sentence-Transformers + Cross-Encoder (local, open-source)
* **Vector & Keyword Stores:** ChromaDB + SQLite FTS5

## 📂 Project Structure

```text
├── app.py                      # Streamlit web UI
├── config.py                   # Central configuration
├── local_secrets.example.py    # Template for local API keys
├── requirements.txt            # Runtime dependencies (Streamlit Cloud)
├── requirements-dev.txt        # PDF extraction, review, and test tools
├── src/                        # Core application modules (rag, guardrails, storage)
├── scripts/                    # PDF extraction, QA validation, embedding CLIs
├── data/
│   ├── raw_pdfs/               # Source bare-act PDFs (gitignored)
│   ├── processed/              # Clean structured JSON files
│   ├── review/                 # Temporary Excel review sheets (gitignored)
│   └── legacy_law_map.json     # Old-to-new section concordance
├── chroma_db/                  # Persistent ChromaDB vector store
└── tests/                      # Retrieval eval, calibration, and unit tests
```

## 💻 Local Setup & Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YourUsername/act-wise.git
   cd act-wise
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # Windows
   python -m venv venv
   .\venv\Scripts\activate

   # macOS / Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your API key:**
   Copy `local_secrets.example.py` to `local_secrets.py` and set `LLM_API_KEY` (never commit `local_secrets.py`).
   On Streamlit Cloud, set `LLM_API_KEY` (and optional overrides) in **App Settings → Secrets**.

5. **Run the app:**
   ```bash
   streamlit run app.py
   ```

## 🎓 About

Developed as a final-year Master of Computer Applications (MCA) academic project demonstrating RAG, hybrid retrieval, and deterministic safety guardrails in the Indian legal domain.
