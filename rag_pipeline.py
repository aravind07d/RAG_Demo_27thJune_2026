"""
RAG pipeline — each function maps to one step in the pipeline.

Run the full demo:  python main.py
Rebuild the index: python main.py --reindex
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import chromadb
import ollama

from config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DATA_DIR,
    EMBEDDING_MODEL,
    LLM_MODEL,
    TOP_K,
)


# ---------------------------------------------------------------------------
# STEP 1 — Load documents
# ---------------------------------------------------------------------------
def load_documents(data_dir: Path = DATA_DIR) -> list[dict]:
    """
    Read all .txt files from the knowledge-base folder.

    Returns a list of dicts: {"source": filename, "text": full content}
    """
    documents = []
    for path in sorted(data_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            documents.append({"source": path.name, "text": text})
    return documents


# ---------------------------------------------------------------------------
# STEP 2 — Chunk documents
# ---------------------------------------------------------------------------
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping character windows.

    Overlap helps so that sentences split across boundaries are still
  retrievable in at least one chunk.
    """
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def chunk_documents(documents: list[dict]) -> list[dict]:
    """Turn each document into many smaller chunks with metadata."""
    all_chunks: list[dict] = []
    for doc in documents:
        for i, chunk in enumerate(chunk_text(doc["text"])):
            all_chunks.append(
                {
                    "text": chunk,
                    "source": doc["source"],
                    "chunk_index": i,
                }
            )
    return all_chunks


# ---------------------------------------------------------------------------
# STEP 3 — Create embeddings (via Ollama)
# ---------------------------------------------------------------------------
def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Convert text into dense vectors using Ollama's embedding API.

    We use nomic-embed-text — a small (~274 MB) model that runs entirely
    on your machine alongside the LLM.
    """
    embeddings: list[list[float]] = []
    for text in texts:
        response = ollama.embed(model=EMBEDDING_MODEL, input=text)
        embeddings.append(response["embeddings"][0])
    return embeddings


# ---------------------------------------------------------------------------
# STEP 4 — Store in vector database (ChromaDB)
# ---------------------------------------------------------------------------
def get_chroma_collection():
    """Open (or create) a persistent ChromaDB collection."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _chunk_id(chunk: dict) -> str:
    """Stable ID so re-indexing the same text does not duplicate rows."""
    key = f"{chunk['source']}::{chunk['chunk_index']}::{chunk['text'][:64]}"
    return hashlib.md5(key.encode()).hexdigest()


def index_chunks(chunks: list[dict]) -> int:
    """
    Embed every chunk and upsert into ChromaDB.

    ChromaDB is an open-source vector database. It stores vectors and lets
    you run fast similarity search without comparing every vector manually.
    """
    collection = get_chroma_collection()
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    ids = [_chunk_id(c) for c in chunks]
    metadatas = [{"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks]

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return len(chunks)


def build_index(data_dir: Path = DATA_DIR) -> int:
    """Run steps 1–4 end-to-end and return the number of chunks indexed."""
    documents = load_documents(data_dir)
    if not documents:
        raise FileNotFoundError(f"No .txt files found in {data_dir}")

    chunks = chunk_documents(documents)
    count = index_chunks(chunks)
    return count


# ---------------------------------------------------------------------------
# STEP 5 — Retrieve relevant chunks
# ---------------------------------------------------------------------------
def retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    """
    Embed the user question and find the top-k most similar chunks.

    Similarity is measured by cosine distance in embedding space —
    chunks whose meaning is closest to the question float to the top.
    """
    collection = get_chroma_collection()
    query_embedding = embed_texts([query])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    retrieved: list[dict] = []
    for doc, meta, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        retrieved.append(
            {
                "text": doc,
                "source": meta["source"],
                "chunk_index": meta["chunk_index"],
                "distance": distance,
            }
        )
    return retrieved


# ---------------------------------------------------------------------------
# STEP 6 — Augment the prompt with retrieved context
# ---------------------------------------------------------------------------
def build_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    """
    Combine the user's question with retrieved passages.

    This is the "Augmentation" in RAG — the LLM sees grounded facts
    instead of relying only on its training memory.
    """
    context_blocks = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        context_blocks.append(
            f"[Source {i}: {chunk['source']}]\n{chunk['text']}"
        )
    context = "\n\n".join(context_blocks)

    return f"""You are a helpful assistant for Acme Robotics employees and customers.
Answer the question using ONLY the context below. If the answer is not in the context, say "I don't have that information in the provided documents."

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


# ---------------------------------------------------------------------------
# STEP 7 — Generate answer with local LLM (Ollama)
# ---------------------------------------------------------------------------
def generate_answer(prompt: str) -> str:
    """Send the augmented prompt to the local Ollama LLM and return the reply."""
    response = ollama.generate(model=LLM_MODEL, prompt=prompt)
    return response["response"].strip()


def ask(question: str, top_k: int = TOP_K, verbose: bool = True) -> dict:
    """
    Full query path: retrieve → augment → generate.

    Returns the answer plus retrieval metadata (useful for demos).
    """
    retrieved = retrieve(question, top_k=top_k)

    if verbose:
        print("\n--- Retrieved chunks ---")
        for i, chunk in enumerate(retrieved, start=1):
            preview = chunk["text"][:120].replace("\n", " ")
            print(f"  {i}. [{chunk['source']}] (distance={chunk['distance']:.4f}) {preview}...")

    prompt = build_prompt(question, retrieved)
    answer = generate_answer(prompt)

    return {
        "question": question,
        "answer": answer,
        "retrieved": retrieved,
        "prompt": prompt,
    }
