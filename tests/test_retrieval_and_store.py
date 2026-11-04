import sqlite3

import numpy as np
import pytest

from pincite.chunker import Chunk
from pincite.retrieval import BM25Search, rrf_fuse, tokenize
from pincite.store import VectorIndex, save_index


def _chunk(cid: str, text: str) -> Chunk:
    doc_id, seq = cid.split("#")
    return Chunk(chunk_id=cid, doc_id=doc_id, seq=int(seq), heading="h", text=text, n_tokens=len(text.split()))


# --- tokenize ---


def test_tokenize_lowercases_and_splits_punctuation():
    assert tokenize("Hello, World-2!") == ["hello", "world", "2"]


# --- rrf ---


def test_rrf_hand_computed_example():
    fused = rrf_fuse([["a", "b"], ["b", "c"]], k=60)
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] == pytest.approx(1 / 62)
    assert [cid for cid, _ in fused] == ["b", "a", "c"]


def test_rrf_ties_break_on_id():
    fused = rrf_fuse([["b"], ["a"]], k=60)  # identical scores
    assert [cid for cid, _ in fused] == ["a", "b"]


def test_rrf_k_shapes_scores():
    fused = dict(rrf_fuse([["a", "b"]], k=1))
    assert fused["a"] == pytest.approx(1 / 2)
    assert fused["b"] == pytest.approx(1 / 3)


def test_rrf_rejects_bad_k():
    with pytest.raises(ValueError):
        rrf_fuse([["a"]], k=0)


def test_rrf_empty_rankings():
    assert rrf_fuse([], k=60) == []
    assert rrf_fuse([[], []], k=60) == []


# --- bm25 ---

CHUNKS = [
    _chunk("alpha#000", "the reranker sorts documents by relevance to a query"),
    _chunk("beta#000", "embeddings turn text into vectors for semantic search"),
    _chunk("gamma#000", "the chat endpoint generates grounded answers with citations"),
]


def test_bm25_exact_term_ranks_first():
    bm25 = BM25Search(CHUNKS)
    results = bm25.search("citations grounded answers", k=3)
    assert results[0][0] == "gamma#000"


def test_bm25_respects_k():
    bm25 = BM25Search(CHUNKS)
    assert len(bm25.search("documents", k=2)) == 2


def test_bm25_empty_query_returns_nothing():
    bm25 = BM25Search(CHUNKS)
    assert bm25.search("!!! ???", k=3) == []


def test_bm25_empty_corpus_returns_nothing():
    bm25 = BM25Search([])
    assert bm25.search("anything", k=3) == []


# --- vector store ---


def test_save_load_roundtrip(tmp_path):
    vectors = np.eye(3, 4, dtype=np.float32)
    db = tmp_path / "index.db"
    save_index(db, CHUNKS, vectors)
    index = VectorIndex.load(db)
    assert [c.chunk_id for c in index.chunks] == [c.chunk_id for c in CHUNKS]
    assert index.dim == 4
    assert index.by_id["beta#000"].text == CHUNKS[1].text


def test_cosine_search_finds_nearest(tmp_path):
    vectors = np.eye(3, 4, dtype=np.float32)
    index = VectorIndex(list(CHUNKS), vectors)
    results = index.search(np.array([0.0, 1.0, 0.0, 0.0]), k=2)
    assert results[0][0] == "beta#000"
    assert results[0][1] == pytest.approx(1.0)
    assert len(results) == 2


def test_search_rejects_wrong_dimension():
    index = VectorIndex(list(CHUNKS), np.eye(3, 4, dtype=np.float32))
    with pytest.raises(ValueError, match="dim"):
        index.search(np.zeros(7), k=1)


def test_load_missing_db_points_at_index_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="pincite index"):
        VectorIndex.load(tmp_path / "absent.db")


def test_save_rejects_length_mismatch(tmp_path):
    with pytest.raises(ValueError):
        save_index(tmp_path / "x.db", CHUNKS, np.eye(2, 4, dtype=np.float32))


def test_store_closes_its_sqlite_connections(tmp_path, monkeypatch):
    # `with sqlite3.connect(...)` only commits or rolls back; it never closes,
    # so the connection leaks until garbage collection (a ResourceWarning on
    # Python 3.13+). Both the write path and the read path must close.
    opened = []
    real_connect = sqlite3.connect

    def tracking_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", tracking_connect)
    db = tmp_path / "index.db"
    save_index(db, CHUNKS, np.eye(3, 4, dtype=np.float32))
    assert [c.chunk_id for c in VectorIndex.load(db).chunks] == [c.chunk_id for c in CHUNKS]
    assert len(opened) == 2
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")
