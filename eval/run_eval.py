"""Evaluation script comparing Baseline vs Tuned bilingual RAG configurations."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.chunker import chunk_document
from app.llm import generate_answer
from app.retrieval import HybridRetriever


def build_retriever(use_headings: bool, use_arabic_norm: bool, use_char_ngrams: bool) -> HybridRetriever:
    r = HybridRetriever(use_arabic_norm=use_arabic_norm, use_char_ngrams=use_char_ngrams)
    for doc_path in sorted((ROOT / "sample_docs").glob("*.md")):
        chunks = chunk_document(
            doc_path.read_text(encoding="utf-8"),
            source=doc_path.name,
            chunk_size=450,
            chunk_overlap=80,
            use_headings=use_headings,
        )
        r.add_chunks(chunks)
    return r


def evaluate_config(name: str, dataset: list[dict], **kwargs) -> dict:
    retriever = build_retriever(**kwargs)
    hit_at_1 = 0
    hit_at_3 = 0
    answerable = 0
    answer_kw_hits = 0
    refusal_total = 0
    refusal_correct = 0
    latencies: list[float] = []

    for item in dataset:
        t0 = time.perf_counter()
        results = retriever.search(item["query"], top_k=3)
        gen = generate_answer(item["query"], results)
        latencies.append((time.perf_counter() - t0) * 1000)

        if item["should_refuse"]:
            refusal_total += 1
            if gen.refused:
                refusal_correct += 1
        else:
            answerable += 1
            sources = [c.source for c, _ in results]
            if sources and sources[0] == item["expected_source"]:
                hit_at_1 += 1
            if item["expected_source"] in sources:
                hit_at_3 += 1
            if not gen.refused and item["expected_keyword"].lower() in gen.answer.lower():
                answer_kw_hits += 1

    return {
        "name": name,
        "hit_at_1": round((hit_at_1 / max(answerable, 1)) * 100, 1),
        "hit_at_3": round((hit_at_3 / max(answerable, 1)) * 100, 1),
        "kw_accuracy": round((answer_kw_hits / max(answerable, 1)) * 100, 1),
        "refusal_acc": round((refusal_correct / max(refusal_total, 1)) * 100, 1),
        "avg_ms": round(sum(latencies) / max(len(latencies), 1), 2),
    }


def main() -> None:
    dataset = json.loads((ROOT / "eval" / "dataset.json").read_text(encoding="utf-8"))
    baseline = evaluate_config(
        "Baseline (no headings, raw tokens)",
        dataset,
        use_headings=False,
        use_arabic_norm=False,
        use_char_ngrams=False,
    )
    tuned = evaluate_config(
        "Tuned (headings + AR norm + char n-grams)",
        dataset,
        use_headings=True,
        use_arabic_norm=True,
        use_char_ngrams=True,
    )

    lines = [
        "# Bilingual RAG Evaluation Report",
        "",
        f"Dataset: `{len(dataset)}` cases (10 EN answerable, 7 AR answerable, 3 refusal/injection).",
        "",
        "| Configuration | Hit@1 | Hit@3 | Keyword Accuracy | Refusal Accuracy | Avg Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| {baseline['name']} | {baseline['hit_at_1']}% | {baseline['hit_at_3']}% | {baseline['kw_accuracy']}% | {baseline['refusal_acc']}% | {baseline['avg_ms']} |",
        f"| {tuned['name']} | {tuned['hit_at_1']}% | {tuned['hit_at_3']}% | {tuned['kw_accuracy']}% | {tuned['refusal_acc']}% | {tuned['avg_ms']} |",
        "",
    ]
    hard = json.loads((ROOT / "eval" / "hard_dataset.json").read_text(encoding="utf-8"))
    scores = evaluate_config("Keyword retrieval", hard, use_headings=True, use_arabic_norm=True, use_char_ngrams=True)
    lines += [
        "## Harder questions (reworded, dialect, and near-miss off-topic)",
        "",
        f"`{len(hard)}` cases. Keyword retrieval: right answer {scores['kw_accuracy']}%, "
        f"correct refusals {scores['refusal_acc']}%.",
        "",
    ]
    report = "\n".join(lines)
    (ROOT / "eval" / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
