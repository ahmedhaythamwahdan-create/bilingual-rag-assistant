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
- **Refusal Guardrails**: Refuses low-scoring questions below `MIN_RELEVANCE_SCORE` and blocks a few common prompt-injection phrases.
- **Zero-Key Local Mode + Cloud Providers**: Runs out of the box with `LLM_PROVIDER=local` and switches to `openai` or `gemini` via `.env`.
- **Evaluation Suite**: `eval/run_eval.py` runs an easy set and a harder set.

## Evaluation Results

These measure the default keyword retrieval with no model.

| Set | Right answer | Correct refusals |
| :--- | :---: | :---: |
| 20 questions worded like the documents (`eval/dataset.json`) | 100% | 100% |
| 18 harder questions (`eval/hard_dataset.json`) | 58% | 50% |

The easy set is too easy to prove much: the untuned baseline also finds the right document every time. The harder set shows the real limit of keyword matching. `RETRIEVAL=embeddings` uses multilingual Gemini embeddings instead; it has not been measured against either set yet, and its refusal threshold is not calibrated.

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

## Security

- Set `APP_PASSWORD` before exposing the app. Uploads and questions are limited to 20 a minute per client.
- Uploads are capped at 1 MB, saved under `data/uploads/`, and all document text is escaped before display.

## Next steps

PDF support, a measured embeddings run, and a proper vector database for larger document sets.
