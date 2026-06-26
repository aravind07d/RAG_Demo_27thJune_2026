"""Central configuration for the RAG demo."""

from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

# Ollama models (all run locally via Ollama)
LLM_MODEL = "llama3.2"              # ~2 GB — generation
EMBEDDING_MODEL = "nomic-embed-text"  # ~274 MB — lightweight embeddings

# Chunking
CHUNK_SIZE = 400       # characters per chunk
CHUNK_OVERLAP = 80     # overlap between chunks for context continuity

# Retrieval
TOP_K = 3              # number of chunks to retrieve per question

# ChromaDB collection name
COLLECTION_NAME = "acme_knowledge_base"
