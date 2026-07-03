"""Markdown chunker with an approximate token budget.

Splits a document into heading-aware blocks (headings, paragraphs, fenced
code kept atomic) and greedily packs them into chunks under a token
budget. Oversized blocks split on sentence boundaries, then by a hard
character window as a last resort, so a pathological input can never
produce an over-budget chunk.

Token counts are approximated without a tokenizer dependency as
max(word count, ceil(chars / 4)), which overestimates for English text.
The default budget of 480 approximate tokens therefore lands chunks
sized for citation precision and rerank granularity; it also stays under
the older v3 embedding generation's 512-token limit for portability.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    seq: int
    heading: str
    text: str
    n_tokens: int


_WORD_RE = re.compile(r"\S+")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE_RE = re.compile(r"^(```|~~~)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def approx_tokens(text: str) -> int:
    if not text.strip():
        return 0
    return max(len(_WORD_RE.findall(text)), math.ceil(len(text) / 4))


@dataclass(frozen=True)
class _Block:
    text: str
    heading: str
    heading_level: int = 0  # 0 for non-heading blocks


def _split_blocks(text: str) -> list[_Block]:
    blocks: list[_Block] = []
    heading_by_level: dict[int, str] = {}

    def current_heading() -> str:
        return " > ".join(heading_by_level[level] for level in sorted(heading_by_level))

    lines = text.splitlines()
    i = 0
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph
        joined = "\n".join(paragraph).strip()
        if joined:
            blocks.append(_Block(joined, current_heading()))
        paragraph = []

    while i < len(lines):
        line = lines[i]
        fence = _FENCE_RE.match(line.strip())
        if fence:
            flush_paragraph()
            marker = fence.group(1)
            code = [line]
            i += 1
            while i < len(lines):
                code.append(lines[i])
                if lines[i].strip().startswith(marker):
                    i += 1
                    break
                i += 1
            blocks.append(_Block("\n".join(code).strip(), current_heading()))
            continue
        heading = _HEADING_RE.match(line)
        if heading:
            flush_paragraph()
            level = len(heading.group(1))
            heading_by_level[level] = heading.group(2).strip()
            for deeper in [l for l in heading_by_level if l > level]:
                del heading_by_level[deeper]
            blocks.append(_Block(line.strip(), current_heading(), heading_level=level))
            i += 1
            continue
        if not line.strip():
            flush_paragraph()
            i += 1
            continue
        paragraph.append(line)
        i += 1
    flush_paragraph()
    return blocks


def _fit(text: str, max_tokens: int) -> list[str]:
    """Split a single block so every piece fits the budget.

    Packing reserves one token per join, which covers the separator's
    contribution to the char-based estimate, so a joined piece can never
    exceed the budget its parts were admitted under.
    """
    if approx_tokens(text) <= max_tokens:
        return [text]
    pieces: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        for fragment in _hard_split(sentence, max_tokens):
            tokens = approx_tokens(fragment)
            join_cost = 1 if current else 0
            if current and current_tokens + join_cost + tokens > max_tokens:
                pieces.append(" ".join(current))
                current, current_tokens = [], 0
                join_cost = 0
            current.append(fragment)
            current_tokens += tokens + join_cost
    if current:
        pieces.append(" ".join(current))
    return pieces


def _hard_split(text: str, max_tokens: int) -> list[str]:
    """Last-resort split for a single oversized sentence.

    Bounds each fragment on BOTH axes of the token approximation: at most
    max_tokens words and at most max_tokens * 4 characters, so the
    invariant holds even for pathological runs of one-letter words or one
    giant unbroken token. Internal whitespace is normalized on this path.
    """
    if approx_tokens(text) <= max_tokens:
        return [text]
    max_chars = max_tokens * 4
    fragments: list[str] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if current:
            fragments.append(" ".join(current))
        current, current_len = [], 0

    for word in text.split():
        while len(word) > max_chars:
            flush()
            fragments.append(word[:max_chars])
            word = word[max_chars:]
        if not word:
            continue
        extra = len(word) + (1 if current else 0)
        if current and (len(current) + 1 > max_tokens or current_len + extra > max_chars):
            flush()
            extra = len(word)
        current.append(word)
        current_len += extra
    flush()
    return fragments


def chunk_markdown(
    doc_id: str, text: str, *, max_tokens: int = 480, title: str = ""
) -> list[Chunk]:
    """Chunk one markdown document into budgeted, citable pieces.

    Chunk ids are stable for a given (document, chunker version) pair:
    ``{doc_id}#{seq:03d}`` in document order, which is what answers cite.
    H1 and H2 headings start a new chunk, so chunks align with the
    document's section structure and a chunk's heading metadata names the
    section it opens; deeper headings pack normally. Guarantees
    approx_tokens(chunk.text) <= max_tokens for every chunk.
    """
    if max_tokens < 8:
        raise ValueError("max_tokens must be at least 8")
    chunks: list[Chunk] = []
    current: list[str] = []
    current_tokens = 0
    current_heading = title

    def flush() -> None:
        nonlocal current, current_tokens
        body = "\n\n".join(current).strip()
        if body:
            seq = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}#{seq:03d}",
                    doc_id=doc_id,
                    seq=seq,
                    heading=current_heading or title,
                    text=body,
                    n_tokens=approx_tokens(body),
                )
            )
        current, current_tokens = [], 0

    for block in _split_blocks(text):
        if block.heading_level and block.heading_level <= 2 and current:
            flush()
        for piece in _fit(block.text, max_tokens):
            tokens = approx_tokens(piece)
            join_cost = 1 if current else 0
            if current and current_tokens + join_cost + tokens > max_tokens:
                flush()
                join_cost = 0
            if not current:
                current_heading = block.heading or title
            current.append(piece)
            current_tokens += tokens + join_cost
    flush()
    return chunks
