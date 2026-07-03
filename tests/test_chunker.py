from pincite.chunker import Chunk, approx_tokens, chunk_markdown

import pytest


def test_approx_tokens_empty():
    assert approx_tokens("") == 0
    assert approx_tokens("   \n\t ") == 0


def test_approx_tokens_word_floor():
    assert approx_tokens("a b c") == 3


def test_approx_tokens_char_based_for_long_words():
    assert approx_tokens("x" * 100) == 25


def test_empty_document_yields_no_chunks():
    assert chunk_markdown("doc", "") == []
    assert chunk_markdown("doc", "\n\n\n") == []


def test_short_document_is_one_chunk():
    chunks = chunk_markdown("doc", "# Title\n\nOne short paragraph.")
    assert len(chunks) == 1
    chunk = chunks[0]
    assert isinstance(chunk, Chunk)
    assert chunk.chunk_id == "doc#000"
    assert chunk.doc_id == "doc"
    assert chunk.seq == 0
    assert "One short paragraph." in chunk.text


def test_chunk_ids_are_sequential():
    text = "\n\n".join(f"Paragraph number {i} with some words in it." for i in range(30))
    chunks = chunk_markdown("d", text, max_tokens=30)
    assert [c.chunk_id for c in chunks] == [f"d#{i:03d}" for i in range(len(chunks))]
    assert len(chunks) > 1


def test_budget_invariant_holds():
    text = "\n\n".join(
        f"Sentence {i} about topic {i % 7}. Another sentence follows here." for i in range(80)
    )
    for max_tokens in (16, 50, 120):
        for chunk in chunk_markdown("d", text, max_tokens=max_tokens):
            assert chunk.n_tokens <= max_tokens
            assert approx_tokens(chunk.text) <= max_tokens


def test_budget_invariant_on_pathological_inputs():
    one_letter_words = "a " * 3000  # word count dominates the estimate
    giant_token = "z" * 5000  # char count dominates, no split points
    exact_multiples = " ".join(["word" * 2] * 500)  # 8-char words, zero ceil slack
    for text in (one_letter_words, giant_token, exact_multiples):
        for chunk in chunk_markdown("d", text, max_tokens=48):
            assert approx_tokens(chunk.text) <= 48


def test_oversized_single_paragraph_splits():
    text = "This is one long sentence that keeps going. " * 100
    chunks = chunk_markdown("d", text, max_tokens=64)
    assert len(chunks) > 1
    assert all(c.n_tokens <= 64 for c in chunks)


def test_heading_path_tracked():
    text = (
        "# Guide\n\nIntro paragraph.\n\n## Setup\n\n"
        + "Setup details here. " * 80
        + "\n\n## Usage\n\nUsage paragraph."
    )
    chunks = chunk_markdown("d", text, max_tokens=60)
    headings = [c.heading for c in chunks]
    assert any("Guide > Setup" in h for h in headings)
    assert any("Guide > Usage" in h for h in headings)


def test_fenced_code_kept_atomic_when_it_fits():
    code = "```python\nx = 1\n\ny = 2\n```"
    chunks = chunk_markdown("d", f"Before.\n\n{code}\n\nAfter.")
    assert len(chunks) == 1
    assert code in chunks[0].text


def test_content_preserved():
    text = "# T\n\nFirst distinctive marker AAA111.\n\nSecond marker.\n\nLast distinctive marker ZZZ999."
    joined = "\n".join(c.text for c in chunk_markdown("d", text, max_tokens=16))
    assert "AAA111" in joined
    assert "ZZZ999" in joined


def test_unicode_safe():
    chunks = chunk_markdown("d", "# Café\n\nNaïve résumé — 数据 テスト ✓")
    assert len(chunks) == 1
    assert chunks[0].n_tokens > 0


def test_tiny_budget_rejected():
    with pytest.raises(ValueError):
        chunk_markdown("d", "text", max_tokens=4)
