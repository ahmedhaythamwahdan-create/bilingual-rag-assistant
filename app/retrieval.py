"""Hybrid TF-IDF + char n-gram retriever with Arabic normalization.

Designed as a lightweight zero-dependency vector store for local runs and evals.
The interface (`add_chunks`, `search`) maps cleanly to Supabase `pgvector` in production.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from app.chunker import Chunk

ARABIC_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
TOKEN_PATTERN = re.compile(r"[\u0600-\u06FF]+|[a-zA-Z0-9]+")

EN_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "to", "for",
    "of", "and", "or", "with", "by", "from", "as", "be", "can", "do", "does",
    "how", "what", "when", "where", "who", "which", "i", "my", "me", "we", "our",
    "you", "your", "it", "this", "that", "if", "about", "there", "much", "many",
}

AR_STOPWORDS = {
    "في", "من", "على", "الى", "إلى", "عن", "مع", "هل", "ما", "متى", "كم", "كيف",
    "او", "أو", "و", "ثم", "لا", "نعم", "هو", "هي", "هم", "ان", "أن", "إن", "كان",
    "هذه", "هذا", "ذلك", "تلك", "التي", "الذي", "بعد", "قبل", "عند", "كل", "اي", "أي",
}


def normalize_arabic(text: str) -> str:
    """Normalize Arabic character variants and strip diacritics for better recall."""
    text = ARABIC_DIACRITICS.sub("", text)
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ة", "ه").replace("ى", "ي")
    return text


def tokenize(text: str, use_arabic_norm: bool = True) -> list[str]:
    """Tokenize bilingual EN/AR text with optional Arabic normalization and light stemming."""
    processed = normalize_arabic(text) if use_arabic_norm else text
    raw_tokens = TOKEN_PATTERN.findall(processed.lower())
    tokens: list[str] = []

    for tok in raw_tokens:
        if tok in EN_STOPWORDS or tok in AR_STOPWORDS:
            continue
        if len(tok) <= 1:
            continue
        # Light Arabic definite article prefix removal ("ال")
        if use_arabic_norm and re.match(r"^ال[\u0600-\u06FF]{2,}$", tok):
            tok = tok[2:]
        elif use_arabic_norm and re.match(r"^و?ال[\u0600-\u06FF]{2,}$", tok):
            tok = tok[3:]
        # Light English suffix normalization for common plurals
        elif tok.isascii() and len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        tokens.append(tok)

    return tokens


def char_ngrams(tokens: list[str], n: int = 3) -> list[str]:
    grams: list[str] = []
    for tok in tokens:
        if len(tok) >= n:
            for i in range(len(tok) - n + 1):
                grams.append(f"#{tok[i:i+n]}#")
    return grams


class HybridRetriever:
    """In-memory + JSON-persisted TF-IDF cosine retriever with char n-gram boost."""

    def __init__(self, use_arabic_norm: bool = True, use_char_ngrams: bool = True):
        self.use_arabic_norm = use_arabic_norm
        self.use_char_ngrams = use_char_ngrams
        self.chunks: list[Chunk] = []
        self._doc_tfs: list[Counter[str]] = []
        self._idf: dict[str, float] = {}
        self._doc_norms: list[float] = []

    def _featurize(self, text: str) -> list[str]:
        words = tokenize(text, use_arabic_norm=self.use_arabic_norm)
        if self.use_char_ngrams:
            return words + char_ngrams(words, n=3)
        return words

    def add_chunks(self, new_chunks: list[Chunk]) -> None:
        self.chunks.extend(new_chunks)
        self._rebuild_index()

    def replace_source(self, source: str, new_chunks: list[Chunk]) -> None:
        self.chunks = [c for c in self.chunks if c.source != source]
        self.chunks.extend(new_chunks)
        self._rebuild_index()

    def clear(self) -> None:
        self.chunks = []
        self._doc_tfs = []
        self._idf = {}
        self._doc_norms = []

    def _rebuild_index(self) -> None:
        self._doc_tfs = []
        df: Counter[str] = Counter()
        for chunk in self.chunks:
            feats = self._featurize(chunk.text)
            tf = Counter(feats)
            self._doc_tfs.append(tf)
            for term in tf:
                df[term] += 1

        n_docs = max(len(self.chunks), 1)
        self._idf = {
            term: math.log((n_docs + 1) / (count + 1)) + 1.0
            for term, count in df.items()
        }

        self._doc_norms = []
        for tf in self._doc_tfs:
            norm_sq = sum((count * self._idf.get(term, 1.0)) ** 2 for term, count in tf.items())
            self._doc_norms.append(math.sqrt(norm_sq) or 1.0)

    def search(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        q_feats = self._featurize(query)
        if not q_feats:
            return []

        q_tf = Counter(q_feats)
        q_norm_sq = sum((count * self._idf.get(term, 1.0)) ** 2 for term, count in q_tf.items())
        q_norm = math.sqrt(q_norm_sq) or 1.0

        scored: list[tuple[Chunk, float]] = []
        for chunk, d_tf, d_norm in zip(self.chunks, self._doc_tfs, self._doc_norms):
            dot = 0.0
            for term, q_count in q_tf.items():
                if term in d_tf:
                    w = self._idf.get(term, 1.0)
                    dot += (q_count * w) * (d_tf[term] * w)
            score = dot / (q_norm * d_norm)
            if score > 0:
                scored.append((chunk, round(score, 4)))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(c) for c in self.chunks]
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self, path: Path) -> None:
        if not path.exists():
            return
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.chunks = [Chunk(**item) for item in payload]
        self._rebuild_index()
