# Basic RAG Demo with Ollama (Local LLM)

A minimal **Retrieval-Augmented Generation (RAG)** pipeline you can run entirely on your machine. This project is designed for demos and learning: each step of the pipeline is a named function with a matching section below.

## What is RAG?

A plain LLM only knows what it was trained on. **RAG** grounds the model on *your* documents:

1. You store company policies, FAQs, manuals, etc.
2. When a user asks a question, the system finds the most relevant passages.
3. Those passages are injected into the prompt.
4. The LLM answers using that context — reducing hallucinations and keeping answers up to date.

```
┌─────────────┐     ┌──────────┐     ┌────────────┐     ┌─────────────┐
│  Documents  │ ──► │  Chunks  │ ──► │ Embeddings │ ──► │ Vector DB   │
│  (your data)│     │ (pieces) │     │ (vectors)  │     │ (ChromaDB)  │
└─────────────┘     └──────────┘     └────────────┘     └──────┬──────┘
                                                                 │
  User question ──► embed question ──► similarity search ───────┘
                                              │
                                              ▼
                                    ┌──────────────────┐
                                    │ Retrieved context │
                                    └────────┬─────────┘
                                             │
                                             ▼
                                    ┌──────────────────┐
                                    │  Ollama LLM       │ ──► Answer
                                    │  (llama3.2)       │
                                    └──────────────────┘
```

---

## The 7 Steps of This RAG Pipeline

| Step | Name | What happens | Code |
|------|------|--------------|------|
| **1** | **Load documents** | Read `.txt` files from `data/` | `load_documents()` |
| **2** | **Chunk** | Split long text into smaller overlapping pieces | `chunk_documents()` |
| **3** | **Embed** | Turn each chunk into a numeric vector (embedding) | `embed_texts()` |
| **4** | **Index** | Store vectors + text in a vector database | `index_chunks()` |
| **5** | **Retrieve** | Embed the question, find top-k similar chunks | `retrieve()` |
| **6** | **Augment** | Build a prompt = context + question | `build_prompt()` |
| **7** | **Generate** | LLM produces the final answer | `generate_answer()` |

Steps 1–4 run once at **index time** (building the knowledge base).  
Steps 5–7 run on every **query** (when a user asks a question).

---

## Why Each Step Matters

### Step 1 — Load documents
Raw knowledge lives in PDFs, Word files, web pages, databases, etc. This demo uses simple `.txt` files in `data/` about a fictional company (**Acme Robotics**). In production you would add loaders for PDF (e.g. PyMuPDF), HTML, Confluence, etc.

### Step 2 — Chunk documents
LLMs have limited context windows, and embeddings work better on focused passages. A 10-page policy manual is split into ~400-character chunks with 80-character overlap so sentences at chunk boundaries are not lost.

**Trade-off:** chunks that are too small lose context; chunks that are too large dilute relevance.

### Step 3 — Embed (vectorize)
An **embedding model** maps text to a list of numbers (a vector). Similar meaning → similar vectors. This is what makes “find passages like this question” possible.

**Model used:** [`nomic-embed-text`](https://ollama.com/library/nomic-embed-text) via Ollama  
- ~274 MB download  
- Runs locally (no API key)  
- Good quality for a lightweight model  

Alternatives: `all-MiniLM-L6-v2` (sentence-transformers), `mxbai-embed-large` (Ollama).

### Step 4 — Index in a vector database
**Do you need a vector database?**

| Approach | When to use |
|----------|-------------|
| **No DB** (numpy + cosine similarity in memory) | Tiny demos, &lt;100 chunks, learning only |
| **Vector DB** (ChromaDB, FAISS, Qdrant, etc.) | Anything beyond a toy — persistence, fast search, scaling |

This project uses **[ChromaDB](https://www.trychroma.com/)** because it is:
- **Open source** (Apache 2.0)
- **Embedded** — no separate server; data stored in `chroma_db/`
- **Simple** — a few lines of Python

For millions of documents you would move to Qdrant, Weaviate, or pgvector — but ChromaDB is ideal for teaching and small demos.

### Step 5 — Retrieve
At query time the question is embedded with the **same** embedding model. ChromaDB returns the `TOP_K` (default: 3) chunks whose vectors are closest to the question vector (cosine similarity).

You will see **distance** scores in the demo output — lower distance = more similar.

### Step 6 — Augment the prompt
Retrieved chunks are pasted into a system-style prompt. The LLM is instructed to answer **only** from that context. This is the “R” in RAG — **retrieval** feeds **generation**.

### Step 7 — Generate
**Model used:** [`llama3.2`](https://ollama.com/library/llama3.2) via Ollama (~2 GB).  
The augmented prompt is sent to Ollama; the model streams back a natural-language answer grounded in your documents.

---

## Tech Stack Summary

| Component | Choice | Why |
|-----------|--------|-----|
| LLM | Ollama `llama3.2` | Local, no API cost, already common in demos |
| Embeddings | Ollama `nomic-embed-text` | Lightweight (~274 MB), same stack as LLM |
| Vector DB | ChromaDB | Open source, embedded, minimal setup |
| Language | Python 3.10+ | Simple scripts, easy to follow |

Everything runs **offline** after models are downloaded.

---

## Prerequisites

1. **Python 3.10+**
2. **[Ollama](https://ollama.com/)** installed and running
3. Pull the required models (one-time):

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

Verify Ollama is up:

```bash
ollama list
```

---

## Setup

```bash
cd 27thJune_Demo_RAG

# Create a virtual environment (recommended)
python -m venv .venv

# Windows
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Run the Demo

### Interactive chat

```bash
python main.py
```

Type questions about Acme Robotics. Try:
- `How many PTO days do new employees get?`
- `What is the AcmeBot X1?`
- `How do I request a demo?`

Type `demo` to run three sample questions. Type `quit` to exit.

### Single question (good for presentations)

```bash
python main.py --question "What is the remote work policy?"
```

### Rebuild the index after editing `data/*.txt`

```bash
python main.py --reindex
```

---

## Project Layout

```
27thJune_Demo_RAG/
├── README.md           ← You are here — pipeline explanation
├── requirements.txt    ← Python dependencies
├── config.py           ← Models, paths, chunk size, top-k
├── rag_pipeline.py     ← Steps 1–7 as functions
├── main.py             ← CLI demo entry point
├── data/               ← Your knowledge base (sample .txt files)
│   ├── company_policy.txt
│   └── product_faq.txt
└── chroma_db/          ← Created on first run (vector index)
```

---

## Configuration (`config.py`)

| Setting | Default | Purpose |
|---------|---------|---------|
| `LLM_MODEL` | `llama3.2` | Ollama model for answers |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Ollama model for vectors |
| `CHUNK_SIZE` | `400` | Characters per chunk |
| `CHUNK_OVERLAP` | `80` | Overlap between chunks |
| `TOP_K` | `3` | Chunks retrieved per question |

---

## Demo Script for Presentations

Suggested flow when explaining to an audience:

1. **Show `data/`** — “This is our private knowledge, not in the LLM’s training data.”
2. **Open `rag_pipeline.py`** — walk through functions 1 → 7.
3. **Run `python main.py --reindex`** — show chunks being indexed (steps 1–4).
4. **Run a question** — show retrieved chunks (step 5) and the final answer (steps 6–7).
5. **Ask something not in the docs** — e.g. “What is the CEO’s salary?” — model should say it doesn’t know.
6. **Edit a `.txt` file**, `--reindex`, ask again — show that answers update without retraining the LLM.

---

## Extending This Demo

- Add PDF support with `pymupdf` or `pypdf`
- Swap `llama3.2` for `phi3`, `mistral`, or any Ollama model
- Try `TOP_K = 1` vs `TOP_K = 5` and compare answer quality
- Replace ChromaDB with in-memory numpy for a “no database” teaching variant
- Add a simple Streamlit or Gradio UI

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `Connection refused` to Ollama | Start Ollama app or run `ollama serve` |
| `model not found` | Run `ollama pull llama3.2` and `ollama pull nomic-embed-text` |
| Empty index | Ensure `data/*.txt` exist; run `python main.py --reindex` |
| Slow first answer | Normal — models load into memory on first call |

---

## License

Demo code is provided for learning. ChromaDB and Ollama have their own licenses; check their sites for commercial use.
