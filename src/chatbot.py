"""RAG chatbot: retrieves relevant context then calls Claude to answer."""
from typing import List, Dict, Tuple

import anthropic

from .config import ANTHROPIC_API_KEY, CLAUDE_MODEL, MAX_HISTORY_TURNS
from .retrieval import retrieve

SYSTEM_PROMPT = """\
You are a concise research assistant. Always respond in Vietnamese. Answer questions strictly using the content provided inside \
<retrieved_context> tags. Do not use any knowledge outside of those documents.

Rules:
1. Keep answers brief — 1 to 3 short paragraphs maximum.
"""

_SYSTEM_WITH_CACHE = [
    {
        "type": "text",
        "text": SYSTEM_PROMPT,
        "cache_control": {"type": "ephemeral"},
    }
]


def _build_context_block(chunks: List[Dict]) -> str:
    if not chunks:
        return ""
    lines = ["<retrieved_context>"]
    for i, chunk in enumerate(chunks, 1):
        lines.append(f"[{i}] Source: {chunk['source']}  (similarity: {chunk['score']:.2f})")
        lines.append(chunk["text"])
        lines.append("")
    lines.append("</retrieved_context>")
    return "\n".join(lines)


class PoliticalEconomyChatbot:
    """Stateful multi-turn chatbot backed by a vector retrieval pipeline."""

    def __init__(self) -> None:
        self.client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        self._history: List[Dict] = []

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def chat(self, user_message: str) -> Tuple[str, List[Dict]]:
        """Process a user message and return *(reply, retrieved_chunks)*."""
        chunks = retrieve(user_message)
        context_block = _build_context_block(chunks)

        if context_block:
            augmented_content = f"{context_block}\n\nUser question: {user_message}"
        else:
            augmented_content = user_message

        # Only the augmented version is sent to the API; store the plain
        # user message in history so past turns don't carry stale context blocks.
        self._history.append({"role": "user", "content": user_message})

        trimmed = self._history[-(MAX_HISTORY_TURNS * 2):]
        # Replace the last user turn with the augmented version for this call
        api_messages = trimmed[:-1] + [{"role": "user", "content": augmented_content}]

        response = self.client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=2048,
            system=_SYSTEM_WITH_CACHE,
            messages=api_messages,
        )

        reply: str = response.content[0].text
        self._history.append({"role": "assistant", "content": reply})

        return reply, chunks

    def reset(self) -> None:
        """Clear conversation history."""
        self._history = []

    @property
    def turn_count(self) -> int:
        return len(self._history) // 2
