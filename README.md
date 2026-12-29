# Bilingual (EN/AR) Policy & FAQ RAG Assistant

A production-minded Retrieval-Augmented Generation (RAG) assistant built with **FastAPI**, **Python**, and a bilingual **English/Arabic (RTL/LTR)** web UI. It answers policy questions strictly from uploaded documents with inline citations (`[1]`, `[2]`), refuses out-of-scope queries and prompt injections, and reports per-request token, latency, and estimated cost metrics.

## Architecture

```mermaid
flowchart LR
    U[User EN / AR] --> UI[Bilingual RTL/LTR Web UI]
    UI --> API[FastAPI Backend]
    API --> G{Guardrails: Injection + Relevance Gate}
    G -->|Blocked / Low Score| R[Safe Refusal in User Language]
    G -->|Grounded| RET[Hybrid Retriever: TF-IDF + Char N-grams + AR Norm]
    RET --> LLM[Pluggable LLM: Local / OpenAI / Gemini]
    LLM --> OUT[Cited Answer + Cost / Latency Telemetry]
```

## Key AI Engineering Features

- **Bilingual Arabic Normalization**: Strips diacritics (`تشكيل`), normalizes Alef/Ta-Marbuta/Ya variants, and removes definite-article prefixes (`ال`).
- **Heading-Aware Chunking**: Preserves Markdown section metadata (`source`, `section`, `language`) for accurate citations.
- **Hallucination & Injection Guardrails**: Refuses out-of-scope questions below `MIN_RELEVANCE_SCORE` and blocks prompt-injection attempts.
- **Zero-Key Local Mode + Cloud Providers**: Runs out of the box with `LLM_PROVIDER=local` and switches to `openai` or `gemini` via `.env`.
- **Automated Evaluation Suite**: `eval/run_eval.py` benchmarks retrieval and grounding across 20 EN/AR/refusal cases.

## Evaluation Results

Dataset: `20` cases (10 EN answerable, 7 AR answerable, 3 refusal/injection).

| Configuration | Hit@1 | Hit@3 | Keyword Accuracy | Refusal Accuracy | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (no headings, raw tokens) | 100.0% | 100.0% | 94.1% | 100.0% | 0.03 |
| Tuned (headings + AR norm + char n-grams) | 100.0% | 100.0% | 100.0% | 100.0% | 0.1 |

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Run web app & API (http://localhost:8000)
uvicorn app.main:app --reload --port 8000

# Run tests & evaluation report
pytest -v
python eval/run_eval.py
```

## Trade-offs & Next Steps

- **Local TF-IDF vs. Dense Embeddings**: Zero external dependencies make local runs fast and deterministic, while cross-lingual queries (asking in Arabic to retrieve English-only docs) would benefit from multilingual dense embeddings stored in **Supabase `pgvector`**.
- **Document Parsing**: Supports `.md` and `.txt` directly; adding PDF extraction (`pypdf`/`pymupdf`) is the next upgrade.
