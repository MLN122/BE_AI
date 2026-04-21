"""FastAPI wrapper around the Political Economy RAG chatbot."""
import uuid
import asyncio
from contextlib import asynccontextmanager
from typing import Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.chatbot import PoliticalEconomyChatbot
from src.ingest import ingest_documents, list_indexed_sources
from src.config import ANTHROPIC_API_KEY


def _warm_resources() -> None:
    """Load the embedding model and open the ChromaDB collection at startup."""
    try:
        from src.retrieval import _resources
        _resources()
        print("Resources pre-warmed successfully.")
    except Exception as exc:
        print(f"Warning: resource pre-warm failed — {exc}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _warm_resources)
    yield


app = FastAPI(title="Political Economy RAG API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Session store: session_id → chatbot instance
_sessions: Dict[str, PoliticalEconomyChatbot] = {}


def _get_session(session_id: str) -> PoliticalEconomyChatbot:
    if session_id not in _sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    return _sessions[session_id]


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class SessionResponse(BaseModel):
    session_id: str


class ChatRequest(BaseModel):
    message: str
    session_id: str


class SourceChunk(BaseModel):
    source: str
    score: float
    text: str


class ChatResponse(BaseModel):
    reply: str
    sources: List[SourceChunk]
    turn: int


class IngestResponse(BaseModel):
    chunks_added: int


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "api_key_set": bool(ANTHROPIC_API_KEY)}


@app.post("/sessions", response_model=SessionResponse, status_code=201)
def create_session():
    """Create a new conversation session."""
    session_id = str(uuid.uuid4())
    _sessions[session_id] = PoliticalEconomyChatbot()
    return {"session_id": session_id}


@app.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: str):
    """Delete a session and its history."""
    _get_session(session_id)
    del _sessions[session_id]


@app.post("/sessions/{session_id}/reset", status_code=204)
def reset_session(session_id: str):
    """Clear conversation history without deleting the session."""
    _get_session(session_id).reset()


@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest):
    """Send a message and get a reply with retrieved sources."""
    bot = _get_session(body.session_id)
    reply, chunks = bot.chat(body.message)
    return ChatResponse(
        reply=reply,
        sources=[SourceChunk(**c) for c in chunks],
        turn=bot.turn_count,
    )


@app.get("/sources", response_model=List[str])
def sources():
    """List all indexed document filenames."""
    return list_indexed_sources()


@app.post("/ingest", response_model=IngestResponse)
def ingest(force: bool = False):
    """Trigger document ingestion. Pass ?force=true to re-index everything."""
    added = ingest_documents(force=force)
    return {"chunks_added": added}
