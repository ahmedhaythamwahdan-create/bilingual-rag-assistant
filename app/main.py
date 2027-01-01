"""FastAPI backend for the Bilingual (EN/AR) Policy & FAQ RAG Assistant."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.chunker import chunk_document
from app.config import BASE_DIR, settings
from app.embeddings import EmbeddingRetriever
from app.llm import generate_answer
from app.retrieval import HybridRetriever
from app.security import guard

def make_retriever() -> HybridRetriever:
    if settings.retrieval == "embeddings":
        if not settings.gemini_api_key:
            raise RuntimeError("RETRIEVAL=embeddings needs GEMINI_API_KEY.")
        return EmbeddingRetriever(settings.gemini_api_key)
    return HybridRetriever(use_arabic_norm=True, use_char_ngrams=True)


retriever = make_retriever()


def bootstrap_sample_docs() -> None:
    """Index the bundled sample documents, then anything uploaded earlier."""
    retriever.clear()
    paths: dict[str, Path] = {}
    for folder in (settings.docs_dir, settings.upload_dir):
        if folder.exists():
            paths.update({p.name: p for p in sorted(folder.glob("*")) if p.suffix.lower() in {".md", ".txt"}})
    chunks = []
    for name, path in paths.items():
        chunks.extend(chunk_document(
            text=path.read_text(encoding="utf-8"),
            source=name,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        ))
    retriever.add_chunks(chunks)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    bootstrap_sample_docs()
    yield


app = FastAPI(
    title="Bilingual EN/AR Policy & FAQ RAG Assistant",
    version="1.0.0",
    description="Grounded RAG assistant with citations, Arabic normalization, refusal guardrails, and cost tracking.",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=8)


class Citation(BaseModel):
    index: int
    source: str
    section: str
    language: str
    score: float
    snippet: str


class AskResponse(BaseModel):
    answer: str
    refused: bool
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    latency_ms: int
    citations: list[Citation]


app.middleware("http")(guard)


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    index_file = BASE_DIR / "static" / "index.html"
    return FileResponse(index_file)


@app.get("/api/health")
def health() -> dict[str, Any]:
    sources = sorted({c.source for c in retriever.chunks})
    return {
        "status": "ok",
        "provider": settings.llm_provider,
        "indexed_chunks": len(retriever.chunks),
        "documents": sources,
    }


@app.get("/api/documents")
def list_documents() -> dict[str, Any]:
    doc_counts: dict[str, dict[str, Any]] = {}
    for c in retriever.chunks:
        entry = doc_counts.setdefault(c.source, {"name": c.source, "language": c.language, "chunks": 0})
        entry["chunks"] += 1
    return {"documents": list(doc_counts.values()), "total_chunks": len(retriever.chunks)}


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
    filename = Path(file.filename or "uploaded.txt").name
    if not filename.lower().endswith((".md", ".txt")):
        raise HTTPException(status_code=400, detail="Only .md and .txt files are supported.")
    raw = await file.read(settings.max_upload_bytes + 1)
    if len(raw) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="File is too large.")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="File must be UTF-8 encoded text.") from exc
    if not text.strip():
        raise HTTPException(status_code=400, detail="File is empty.")

    chunks = chunk_document(
        text=text,
        source=filename,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    retriever.replace_source(filename, chunks)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    (settings.upload_dir / filename).write_bytes(raw)
    return {"uploaded": filename, "chunks_added": len(chunks), "total_chunks": len(retriever.chunks)}


@app.post("/api/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    retrieved = retriever.search(payload.query, top_k=payload.top_k)
    result = generate_answer(payload.query, retrieved)
    citations = [
        Citation(
            index=i,
            source=chunk.source,
            section=chunk.section,
            language=chunk.language,
            score=score,
            snippet=chunk.text,
        )
        for i, (chunk, score) in enumerate(retrieved, start=1)
    ] if not result.refused else []

    return AskResponse(
        answer=result.answer,
        refused=result.refused,
        provider=result.provider,
        model=result.model,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        estimated_cost_usd=result.estimated_cost_usd,
        latency_ms=result.latency_ms,
        citations=citations,
    )
