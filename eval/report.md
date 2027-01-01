# Bilingual RAG Evaluation Report

Dataset: `20` cases (10 EN answerable, 7 AR answerable, 3 refusal/injection).

| Configuration | Hit@1 | Hit@3 | Keyword Accuracy | Refusal Accuracy | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (no headings, raw tokens) | 100.0% | 100.0% | 94.1% | 100.0% | 0.09 |
| Tuned (headings + AR norm + char n-grams) | 100.0% | 100.0% | 100.0% | 100.0% | 0.09 |

## Harder questions (reworded, dialect, and near-miss off-topic)

`18` cases. Keyword retrieval: right answer 58.3%, correct refusals 50.0%.
