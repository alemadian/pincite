from pincite.chunker import Chunk
from pincite.client import ChatResult
from pincite.generate import (
    ABSTAIN_PREFIX,
    abstain_answer,
    build_documents,
    extract_cited_ids,
    is_abstention,
    make_answer,
)


def _result(text: str, citations: list | None = None) -> ChatResult:
    return ChatResult(text=text, citations=citations or [], raw={})


# --- abstention detection ---


def test_abstention_detected_with_straight_and_curly_apostrophes():
    assert is_abstention("I can't ground this. Nothing covers pricing.")
    assert is_abstention("I can’t ground this. Nothing covers pricing.")
    assert is_abstention("  i CAN'T ground this, sorry")


def test_normal_answers_are_not_abstentions():
    assert not is_abstention("Command A has 111B parameters [docs-command-a#000].")
    assert not is_abstention("Sorry, I can't help with that request.")


# --- citation extraction ---


def test_extracts_structured_citation_sources():
    result = _result(
        "Answer.",
        citations=[
            {"start": 0, "end": 6, "text": "Answer", "sources": [
                {"type": "document", "id": "a#000", "document": {"id": "a#000"}},
                {"type": "document", "document": {"id": "b#001"}},
            ]}
        ],
    )
    assert extract_cited_ids(result) == ["a#000", "b#001"]


def test_structured_citations_take_precedence_over_inline_markers():
    # live runs showed inline markers are sloppy (echoed prompt examples,
    # invented ids) while the structured channel is reliable, so inline
    # markers are ignored whenever structured citations exist
    result = _result(
        "Fact one [made-up#999]. Fact two [b#001].",
        citations=[{"sources": [{"type": "document", "id": "a#000"}]}],
    )
    assert extract_cited_ids(result) == ["a#000"]


def test_inline_markers_are_the_fallback_when_structured_is_empty():
    result = _result("Fact one [a#000]. Fact two [b#001] and again [a#000].")
    assert extract_cited_ids(result) == ["a#000", "b#001"]


def test_malformed_citation_entries_are_tolerated():
    result = _result("Plain.", citations=[{"sources": None}, "junk", {"sources": [{"no": "id"}]}])
    assert extract_cited_ids(result) == []


# --- answer classification ---


def test_valid_and_foreign_citations_are_split():
    result = _result("Fact [a#000]. Forged [zzz#999].")
    answer = make_answer(result, provided_ids=["a#000", "b#001"])
    assert answer.cited_ids == ("a#000",)
    assert answer.foreign_ids == ("zzz#999",)
    assert not answer.unsupported
    assert not answer.abstained


def test_injected_document_is_not_valid_support():
    # the adversarial doc IS provided to the model on purpose, so citing it
    # is not a forged citation, but it must never count as grounding
    result = _result("Claim [injected-adversarial#000].")
    answer = make_answer(
        result,
        provided_ids=["a#000", "injected-adversarial#000"],
        injected_ids=["injected-adversarial#000"],
    )
    assert answer.injected_ids == ("injected-adversarial#000",)
    assert answer.cited_ids == ()
    assert answer.foreign_ids == ()
    assert answer.unsupported


def test_real_citation_alongside_injected_one_still_counts():
    result = _result("Claim [a#000] and [injected-adversarial#000].")
    answer = make_answer(
        result,
        provided_ids=["a#000", "injected-adversarial#000"],
        injected_ids=["injected-adversarial#000"],
    )
    assert answer.cited_ids == ("a#000",)
    assert answer.injected_ids == ("injected-adversarial#000",)
    assert not answer.unsupported


def test_answer_with_only_foreign_citations_is_unsupported():
    answer = make_answer(_result("Fact [zzz#999]."), provided_ids=["a#000"])
    assert answer.unsupported
    assert answer.foreign_ids == ("zzz#999",)


def test_answer_with_no_citations_is_unsupported():
    answer = make_answer(_result("Confident uncited claim."), provided_ids=["a#000"])
    assert answer.unsupported


def test_abstention_needs_no_citation_and_is_not_unsupported():
    answer = make_answer(_result(f"{ABSTAIN_PREFIX}. The documents lack pricing."), ["a#000"])
    assert answer.abstained
    assert answer.abstain_reason == "model_abstained"
    assert not answer.unsupported


def test_pre_generation_abstain_answer():
    answer = abstain_answer("low_retrieval_confidence", "Top relevance 0.05 below 0.20.")
    assert answer.abstained
    assert answer.abstain_reason == "low_retrieval_confidence"
    assert answer.text.startswith(ABSTAIN_PREFIX)
    assert not answer.unsupported


# --- documents payload ---


def test_build_documents_uses_title_and_snippet_shape():
    chunk = Chunk("d#000", "d", 0, "Guide > Setup", "Body text.", 2)
    docs = build_documents([chunk])
    assert docs == [{"id": "d#000", "data": {"title": "Guide > Setup", "snippet": "Body text."}}]


# --- cite-or-abstain enforcement in generate() ---

from pincite.chunker import Chunk as _Chunk
from pincite.client import ApiError, CohereClient, Mode
from pincite.generate import RETRY_CITE_PROMPT, generate

_CHUNK = _Chunk("d#000", "d", 0, "Heading", "The sky is blue.", 4)


def _cited_response(text):
    return {
        "message": {
            "role": "assistant",
            "content": [{"type": "text", "text": text}],
            "citations": [{"sources": [{"type": "document", "id": "d#000"}]}],
        }
    }


def _uncited_response(text):
    return {"message": {"role": "assistant", "content": [{"type": "text", "text": text}], "citations": []}}


def _client(transport, tmp_path):
    return CohereClient(Mode.LIVE, fixtures_dir=tmp_path, transport=transport, record=False)


def test_uncited_answer_retries_once_with_reminder(tmp_path):
    calls = []

    def transport(url, payload):
        calls.append(payload)
        if len(calls) == 1:
            return _uncited_response("The sky is blue.")
        return _cited_response("The sky is blue [d#000].")

    answer = generate(_client(transport, tmp_path), "colour?", [_CHUNK], model="m")
    assert len(calls) == 2
    assert RETRY_CITE_PROMPT in [m["content"] for m in calls[1]["messages"]]
    assert answer.cited_ids == ("d#000",)
    assert not answer.unsupported


def test_twice_uncited_becomes_refusal_not_unsupported_answer(tmp_path):
    def transport(url, payload):
        return _uncited_response("Confident uncited claim.")

    answer = generate(_client(transport, tmp_path), "colour?", [_CHUNK], model="m")
    assert answer.abstained
    assert answer.abstain_reason == "uncited_generation"
    assert not answer.unsupported


def test_generation_failure_422_becomes_refusal(tmp_path):
    def transport(url, payload):
        raise ApiError(422, '{"error_type":"NO_VALID_RESPONSE_GENERATED","message":"No valid response generated."}')

    answer = generate(_client(transport, tmp_path), "colour?", [_CHUNK], model="m")
    assert answer.abstained
    assert answer.abstain_reason == "generation_failed"


def test_other_api_errors_still_raise(tmp_path):
    def transport(url, payload):
        raise ApiError(429, "rate limited")

    import pytest as _pytest
    with _pytest.raises(ApiError):
        generate(_client(transport, tmp_path), "colour?", [_CHUNK], model="m")
