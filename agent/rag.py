"""RAG over the user's own notes and theses.

Corpus: every note (including old theses) plus each current watchlist thesis.
Each item is embedded once (document task type) and stored in SQLite as a
normalized float32 vector, tagged "model@dim" so a model change re-embeds
everything automatically. A search embeds the query (query task type), stacks
the stored vectors into one numpy matrix and takes the top-k by cosine
similarity above a minimum score. No vector database needed at this scale.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agent.llm import LLMClient
from agent.memory import Memory

# Cosine-similarity cutoff, tuned with evals/retrieval for gemini-embedding-001 @ 768
# (2026-12-12): keeps every relevant top-3 hit (lowest 0.64), cuts irrelevant results
# from 34/34 to 9/34, and returns nothing for queries with no matching note (best 0.57).
# Embedding scores sit in a narrow band, so retune if MODEL_EMBED or EMBED_DIM changes.
DEFAULT_MIN_SCORE = 0.62


@dataclass
class Hit:
    source: str  # "note" | "thesis"
    key: str  # note id or symbol
    symbol: str | None
    kind: str  # "note" | "thesis" (old) | "current_thesis"
    date: str
    text: str
    score: float


def to_blob(vector: list[float]) -> bytes:
    v = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(v))
    return (v / norm if norm > 0 else v).astype(np.float32).tobytes()


class NotesIndex:
    def __init__(
        self,
        memory: Memory,
        llm: LLMClient,
        model: str,
        dim: int,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> None:
        self.memory = memory
        self.llm = llm
        self.model = model
        self.dim = dim
        self.min_score = min_score

    @property
    def tag(self) -> str:
        return f"{self.model}@{self.dim}"

    def index_pending(self) -> int:
        """Embed everything not yet embedded with the current model. Raises LLMError
        (items stay pending and are retried next time)."""
        pending = self.memory.pending_embeddings(self.tag)
        if not pending:
            return 0
        vectors = self.llm.embed(self.model, [p["text"] for p in pending], "document", self.dim)
        for item, vec in zip(pending, vectors, strict=True):
            self.memory.store_embedding(item["source"], item["key"], to_blob(vec), self.tag)
        return len(pending)

    def reindex(self) -> int:
        """Drop all stored embeddings and embed everything again."""
        self.memory.reset_embeddings()
        return self.index_pending()

    def search(self, query: str, k: int = 3, symbol: str | None = None) -> list[Hit]:
        """Top-k items by cosine similarity to the query, best first."""
        self.index_pending()
        items = self.memory.embedded_items(self.tag, symbol=symbol)
        if not items:
            return []
        (qvec,) = self.llm.embed(self.model, [query], "query", self.dim)
        q = np.frombuffer(to_blob(qvec), dtype=np.float32)
        matrix = np.vstack([np.frombuffer(i["embedding"], dtype=np.float32) for i in items])
        if matrix.shape[1] != q.shape[0]:
            return []  # stale vectors of another size; the tag check should prevent this
        scores = matrix @ q
        order = np.argsort(-scores)[:k]
        return [
            Hit(
                source=items[i]["source"],
                key=items[i]["key"],
                symbol=items[i]["symbol"],
                kind=items[i]["kind"],
                date=items[i]["date"][:10],
                text=items[i]["text"],
                score=round(float(scores[i]), 3),
            )
            for i in order
            if scores[i] >= self.min_score
        ]
