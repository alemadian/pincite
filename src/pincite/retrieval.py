"""Sparse retrieval and rank fusion.

BM25 provides the lexical leg of hybrid retrieval (rank_bm25, pure
Python). Reciprocal rank fusion merges the BM25 and dense rankings
without needing their scores to be comparable; the downstream Cohere
Rerank stage then does the fine-grained ordering.
"""

from __future__ import annotations

import re
from typing import Sequence

from rank_bm25 import BM25Okapi

from .chunker import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Search:
    def __init__(self, chunks: Sequence[Chunk]):
        self._ids = [c.chunk_id for c in chunks]
        corpus_tokens = [tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(corpus_tokens) if any(corpus_tokens) else None

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        query_tokens = tokenize(query)
        if not query_tokens or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(
            zip(self._ids, (float(s) for s in scores)),
            key=lambda item: (-item[1], item[0]),
        )
        return ranked[:k]


def rrf_fuse(rankings: Sequence[Sequence[str]], *, k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: score(id) = sum over rankings of 1 / (k + rank).

    Ranks are 1-based. Ties break on id so fusion is fully deterministic.
    """
    if k < 1:
        raise ValueError("rrf k must be >= 1")
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
