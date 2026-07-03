#!/usr/bin/env python3
"""Fetch and pin the corpus snapshot.

Fetches a curated list of public Cohere documentation and marketing pages,
saves each as markdown under corpus/, and writes corpus/manifest.json with
the source URL, fetch timestamp, sha256, and fetch method for each page.

docs.cohere.com serves clean markdown natively when you append `.md` to a
page URL. Marketing and blog pages on cohere.com are JavaScript-rendered,
so those go through the r.jina.ai reader, which returns a markdown
rendering of the same public page.

Run from the repo root:

    python scripts/fetch_corpus.py

Re-running refetches everything and rewrites the manifest, which changes
the pinned snapshot. Do that deliberately, not casually.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = REPO_ROOT / "corpus"
MANIFEST_PATH = CORPUS_DIR / "manifest.json"

USER_AGENT = "pincite-corpus-fetch/0.1 (pinned research snapshot; contact via repo)"
TIMEOUT = 45.0
MIN_BYTES = 400

# (doc_id, url, method). Method "docs-md" appends .md and fetches directly;
# "jina" fetches a markdown rendering via the r.jina.ai reader.
PAGES: list[tuple[str, str, str]] = [
    ("docs-the-cohere-platform", "https://docs.cohere.com/docs/the-cohere-platform", "docs-md"),
    ("docs-models", "https://docs.cohere.com/docs/models", "docs-md"),
    ("docs-command-a", "https://docs.cohere.com/docs/command-a", "docs-md"),
    ("docs-command-a-plus", "https://docs.cohere.com/docs/command-a-plus", "docs-md"),
    ("docs-cohere-embed", "https://docs.cohere.com/docs/cohere-embed", "docs-md"),
    ("docs-embeddings", "https://docs.cohere.com/docs/embeddings", "docs-md"),
    ("docs-rerank", "https://docs.cohere.com/docs/rerank", "docs-md"),
    ("docs-rerank-overview", "https://docs.cohere.com/docs/rerank-overview", "docs-md"),
    ("docs-reranking-best-practices", "https://docs.cohere.com/docs/reranking-best-practices", "docs-md"),
    ("docs-rag", "https://docs.cohere.com/docs/retrieval-augmented-generation-rag", "docs-md"),
    ("docs-rag-citations", "https://docs.cohere.com/docs/rag-citations", "docs-md"),
    ("docs-tool-use-overview", "https://docs.cohere.com/docs/tool-use-overview", "docs-md"),
    ("docs-agentic-rag", "https://docs.cohere.com/docs/agentic-rag", "docs-md"),
    ("docs-safety-modes", "https://docs.cohere.com/docs/safety-modes", "docs-md"),
    ("docs-tokens-and-tokenizers", "https://docs.cohere.com/docs/tokens-and-tokenizers", "docs-md"),
    ("docs-rate-limits", "https://docs.cohere.com/docs/rate-limits", "docs-md"),
    ("docs-structured-outputs", "https://docs.cohere.com/docs/structured-outputs", "docs-md"),
    ("docs-deployment-options", "https://docs.cohere.com/docs/deployment-options-overview", "docs-md"),
    ("docs-private-deployment", "https://docs.cohere.com/docs/private-deployment-overview", "docs-md"),
    ("docs-single-container", "https://docs.cohere.com/docs/single-container-on-private-clouds", "docs-md"),
    ("docs-north-mini-code", "https://docs.cohere.com/docs/north-mini-code-1.0", "docs-md"),
    ("site-north", "https://cohere.com/north", "jina"),
    ("site-security", "https://cohere.com/security", "jina"),
    ("blog-north-ga", "https://cohere.com/blog/north-ga", "jina"),
    ("blog-meet-north", "https://cohere.com/blog/meet-north", "jina"),
]


def _get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/markdown, text/plain, */*"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return resp.read().decode("utf-8", "replace")


def _strip_docs_banner(text: str) -> str:
    """Drop the fetch banner docs.cohere.com prepends to .md responses."""
    if "append .md to the page URL" not in text[:600]:
        return text
    idx = text.find("\n# ")
    if text.startswith("# "):
        return text
    return text[idx + 1 :] if idx >= 0 else text


def fetch_docs_md(url: str) -> tuple[str, str]:
    text = _strip_docs_banner(_get(url + ".md"))
    title = ""
    for line in text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
            break
    return text, title


def fetch_jina(url: str) -> tuple[str, str]:
    raw = _get("https://r.jina.ai/" + url)
    title = ""
    body = raw
    head, sep, tail = raw.partition("\nMarkdown Content:\n")
    if sep:
        body = tail
        for line in head.splitlines():
            if line.startswith("Title:"):
                title = line[len("Title:") :].strip()
                break
    return body.strip() + "\n", title


def main() -> int:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    documents = []
    ok = blocked = 0
    for doc_id, url, method in PAGES:
        entry: dict = {"id": doc_id, "url": url, "method": method}
        try:
            text, title = fetch_docs_md(url) if method == "docs-md" else fetch_jina(url)
            if len(text.encode("utf-8")) < MIN_BYTES:
                raise ValueError(f"body too small ({len(text)} chars), likely an error page")
            path = CORPUS_DIR / f"{doc_id}.md"
            path.write_text(text, encoding="utf-8")
            entry.update(
                {
                    "status": "ok",
                    "file": path.name,
                    "title": title or doc_id,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "bytes": path.stat().st_size,
                    "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
            )
            ok += 1
            print(f"ok      {doc_id}  ({entry['bytes']} bytes)")
        except (urllib.error.URLError, urllib.error.HTTPError, ValueError, TimeoutError) as err:
            entry.update({"status": "blocked", "note": str(err)[:200]})
            blocked += 1
            print(f"BLOCKED {doc_id}: {err}")
        documents.append(entry)
        time.sleep(2.5 if method == "jina" else 0.8)

    manifest = {
        "schema": "pincite-corpus-manifest/v1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tool": "scripts/fetch_corpus.py",
        "attribution": (
            "All corpus content belongs to Cohere and was snapshotted from the public "
            "pages listed below for a research and demo project. See per-document source URLs."
        ),
        "documents": documents,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n{ok} fetched, {blocked} blocked. Manifest: {MANIFEST_PATH}")
    return 0 if ok >= 15 else 1


if __name__ == "__main__":
    sys.exit(main())
