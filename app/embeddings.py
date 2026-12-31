"""Retrieval with multilingual Gemini embeddings, so wording and language can differ."""
from __future__ import annotations

import math

import httpx

from app.chunker import Chunk
from app.retrieval import HybridRetriever

MODEL = "gemini-embedding-001"
BATCH = 100


def embed(texts: list[str], task_type: str, api_key: str) -> list[list[float]]:
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH):
        resp = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:batchEmbedContents",
            headers={"x-goog-api-key": api_key},
            json={"requests": [
                {"model": f"models/{MODEL}", "content": {"parts": [{"text": t}]}, "taskType": task_type}
                for t in texts[start:start + BATCH]
            ]},
            timeout=60.0,
        )
        resp.raise_for_status()
        vectors.extend(e["values"] for e in resp.json()["embeddings"])
    return [_unit(v) for v in vectors]


def _unit(v: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


class EmbeddingRetriever(HybridRetriever):
    def __init__(self, api_key: str):
        super().__init__()
        self.api_key = api_key
        self._cache: dict[str, list[float]] = {}

    def _rebuild_index(self) -> None:
        missing = [c.text for c in self.chunks if c.text not in self._cache]
        if missing:
            self._cache.update(zip(missing, embed(missing, "RETRIEVAL_DOCUMENT", self.api_key)))

    def search(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        q = embed([query], "RETRIEVAL_QUERY", self.api_key)[0]
        scored = [(c, round(sum(a * b for a, b in zip(q, self._cache[c.text])), 4)) for c in self.chunks]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]
