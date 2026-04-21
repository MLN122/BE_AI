"""Central configuration loaded from environment variables and .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data" / "documents")))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", str(BASE_DIR / "chroma_db")))

ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL: str = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")

# Local sentence-transformer model for embeddings (no extra API key needed)
EMBEDDING_MODEL: str = "BAAI/bge-m3"
EMBEDDING_MODEL_DIR = Path(
	os.getenv("EMBEDDING_MODEL_DIR", str(BASE_DIR / "models" / "bge-m3"))
)

import torch
EMBEDDING_DEVICE: str = os.getenv("EMBEDDING_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
COLLECTION_NAME: str = "political_economy"

# Chunking
CHUNK_SIZE: int = 500        # characters per chunk
CHUNK_OVERLAP: int = 100    # overlap between consecutive chunks

# Retrieval
TOP_K_RESULTS: int = 5

# Chat
MAX_HISTORY_TURNS: int = 10  # kept message pairs in context window
