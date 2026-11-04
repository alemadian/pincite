"""Chunk and vector persistence: SQLite plus numpy, nothing heavier.

The corpus is small enough that exact cosine search over a normalized
in-memory matrix is both simpler and faster to audit than an ANN index.
SQLite keeps chunks and embeddings in one rebuildable file under var/.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Sequence

import numpy as np

from .chunker import Chunk

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id   TEXT NOT NULL,
    seq      INTEGER NOT NULL,
    heading  TEXT NOT NULL,
    text     TEXT NOT NULL,
    n_tokens INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id TEXT PRIMARY KEY REFERENCES chunks(chunk_id),
    dim      INTEGER NOT NULL,
    vec      BLOB NOT NULL
);
"""


def save_index(db_path: str | Path, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
    if len(chunks) != vectors.shape[0]:
        raise ValueError(f"{len(chunks)} chunks but {vectors.shape[0]} vectors")
    vectors = np.asarray(vectors, dtype=np.float32)
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # the connection's own context manager commits but never closes, so
    # closing() wraps it to release the file handle when the block exits
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.executescript(_SCHEMA)
        conn.execute("DELETE FROM embeddings")
        conn.execute("DELETE FROM chunks")
        conn.executemany(
            "INSERT INTO chunks (chunk_id, doc_id, seq, heading, text, n_tokens) VALUES (?, ?, ?, ?, ?, ?)",
            [(c.chunk_id, c.doc_id, c.seq, c.heading, c.text, c.n_tokens) for c in chunks],
        )
        conn.executemany(
            "INSERT INTO embeddings (chunk_id, dim, vec) VALUES (?, ?, ?)",
            [
                (c.chunk_id, vectors.shape[1], vectors[i].tobytes())
                for i, c in enumerate(chunks)
            ],
        )


class VectorIndex:
    """Chunks plus a unit-normalized embedding matrix for cosine search."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        if len(chunks) != vectors.shape[0]:
            raise ValueError(f"{len(chunks)} chunks but {vectors.shape[0]} vectors")
        self.chunks = chunks
        self.by_id = {c.chunk_id: c for c in chunks}
        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        self._matrix = matrix / np.maximum(norms, 1e-12)
        self.dim = int(matrix.shape[1])

    @classmethod
    def load(cls, db_path: str | Path) -> "VectorIndex":
        db_path = Path(db_path)
        if not db_path.exists():
            raise FileNotFoundError(
                f"index not found at {db_path}; build it with `pincite index`"
            )
        with closing(sqlite3.connect(db_path)) as conn:
            rows = conn.execute(
                "SELECT c.chunk_id, c.doc_id, c.seq, c.heading, c.text, c.n_tokens, e.dim, e.vec "
                "FROM chunks c JOIN embeddings e ON e.chunk_id = c.chunk_id "
                "ORDER BY c.doc_id, c.seq"
            ).fetchall()
        if not rows:
            raise ValueError(f"index at {db_path} is empty")
        chunks = [Chunk(r[0], r[1], r[2], r[3], r[4], r[5]) for r in rows]
        dim = rows[0][6]
        vectors = np.vstack(
            [np.frombuffer(r[7], dtype=np.float32).reshape(1, dim) for r in rows]
        )
        return cls(chunks, vectors)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[str, float]]:
        """Top-k chunk ids by cosine similarity, ties broken by chunk id."""
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            raise ValueError(f"query dim {q.shape[0]} does not match index dim {self.dim}")
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        scores = self._matrix @ q
        ranked = sorted(
            ((c.chunk_id, float(scores[i])) for i, c in enumerate(self.chunks)),
            key=lambda item: (-item[1], item[0]),
        )
        return ranked[:k]
