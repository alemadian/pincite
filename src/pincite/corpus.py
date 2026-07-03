"""Pinned corpus: manifest loading and integrity verification.

The corpus is a snapshot, not a mirror. manifest.json records the source
URL, fetch timestamp, and sha256 for every file, and verify_manifest
recomputes hashes so any silent edit to the snapshot is caught in CI.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

MANIFEST_SCHEMA = "pincite-corpus-manifest/v1"


@dataclass(frozen=True)
class CorpusDoc:
    doc_id: str
    title: str
    url: str
    path: Path
    text: str


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest(manifest_path: str | Path) -> dict:
    return json.loads(Path(manifest_path).read_text(encoding="utf-8"))


def verify_manifest(manifest_path: str | Path) -> list[str]:
    """Return a list of integrity problems; empty means the snapshot is intact."""
    manifest_path = Path(manifest_path)
    problems: list[str] = []
    if not manifest_path.exists():
        return [f"manifest not found: {manifest_path}"]
    manifest = load_manifest(manifest_path)
    if manifest.get("schema") != MANIFEST_SCHEMA:
        problems.append(f"unexpected manifest schema: {manifest.get('schema')!r}")
    corpus_dir = manifest_path.parent

    seen_ids: set[str] = set()
    listed_files: set[str] = set()
    for entry in manifest.get("documents", []):
        doc_id = entry.get("id", "<missing id>")
        if doc_id in seen_ids:
            problems.append(f"duplicate doc id: {doc_id}")
        seen_ids.add(doc_id)
        status = entry.get("status")
        if status == "blocked":
            if not entry.get("note"):
                problems.append(f"{doc_id}: blocked entry has no note")
            continue
        if status != "ok":
            problems.append(f"{doc_id}: unknown status {status!r}")
            continue
        for field in ("url", "file", "sha256", "fetched_at"):
            if not entry.get(field):
                problems.append(f"{doc_id}: missing manifest field {field!r}")
        file_name = entry.get("file")
        if not file_name:
            continue
        listed_files.add(file_name)
        path = corpus_dir / file_name
        if not path.exists():
            problems.append(f"{doc_id}: file missing: {path.name}")
            continue
        if path.stat().st_size == 0:
            problems.append(f"{doc_id}: file is empty: {path.name}")
        actual = sha256_file(path)
        if actual != entry.get("sha256"):
            problems.append(f"{doc_id}: sha256 mismatch (file changed since snapshot)")

    for stray in sorted(corpus_dir.glob("*.md")):
        if stray.name not in listed_files:
            problems.append(f"file not in manifest: {stray.name}")
    return problems


def load_documents(manifest_path: str | Path) -> list[CorpusDoc]:
    """Load all fetched documents in manifest order."""
    manifest_path = Path(manifest_path)
    manifest = load_manifest(manifest_path)
    corpus_dir = manifest_path.parent
    docs: list[CorpusDoc] = []
    for entry in manifest.get("documents", []):
        if entry.get("status") != "ok":
            continue
        path = corpus_dir / entry["file"]
        docs.append(
            CorpusDoc(
                doc_id=entry["id"],
                title=entry.get("title", entry["id"]),
                url=entry["url"],
                path=path,
                text=path.read_text(encoding="utf-8"),
            )
        )
    return docs
