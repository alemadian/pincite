import json

import pytest

from pincite.client import (
    ApiError,
    CohereClient,
    FixtureMissingError,
    MissingAPIKeyError,
    Mode,
    fixture_key,
    scrub,
)


def _embed_response(dim: int = 4, n: int = 1) -> dict:
    return {"id": "r", "embeddings": {"float": [[0.1] * dim for _ in range(n)]}}


# --- fixture keys ---


def test_fixture_key_is_order_independent():
    a = fixture_key("embed", {"model": "m", "texts": ["x"]})
    b = fixture_key("embed", {"texts": ["x"], "model": "m"})
    assert a == b


def test_fixture_key_changes_with_payload_and_endpoint():
    base = fixture_key("embed", {"texts": ["x"]})
    assert fixture_key("embed", {"texts": ["y"]}) != base
    assert fixture_key("rerank", {"texts": ["x"]}) != base


# --- scrub ---


def test_scrub_removes_secret_keys_but_keeps_usage_counters():
    doc = {
        "Authorization": "Bearer sk-abc123",
        "api_key": "xyz",
        "usage": {"input_tokens": 5, "access_token": "nope"},
        "note": "sent with Bearer sk-something attached",
    }
    clean = scrub(doc)
    assert clean["Authorization"] == "[scrubbed]"
    assert clean["api_key"] == "[scrubbed]"
    assert clean["usage"]["input_tokens"] == 5
    assert clean["usage"]["access_token"] == "[scrubbed]"
    assert "sk-something" not in clean["note"]


# --- modes and auth ---


def test_live_mode_without_key_or_transport_raises(tmp_path):
    with pytest.raises(MissingAPIKeyError, match="COHERE_API_KEY"):
        CohereClient(Mode.LIVE, fixtures_dir=tmp_path)


def test_live_mode_with_injected_transport_needs_no_key(tmp_path):
    client = CohereClient(Mode.LIVE, fixtures_dir=tmp_path, transport=lambda url, p: _embed_response())
    result = client.embed(["hello"], model="m", input_type="search_query")
    assert result.embeddings == [[0.1] * 4]


def test_replay_miss_raises_with_remediation_hint(tmp_path):
    client = CohereClient(Mode.REPLAY, fixtures_dir=tmp_path)
    with pytest.raises(FixtureMissingError, match="live mode"):
        client.embed(["hello"], model="m", input_type="search_query")


# --- record then replay ---


def test_record_then_replay_roundtrip(tmp_path):
    calls = []

    def transport(url, payload):
        calls.append(url)
        return _embed_response()

    live = CohereClient(Mode.LIVE, fixtures_dir=tmp_path, transport=transport)
    first = live.embed(["hello"], model="m", input_type="search_query")

    replay = CohereClient(Mode.REPLAY, fixtures_dir=tmp_path)
    second = replay.embed(["hello"], model="m", input_type="search_query")

    assert first.embeddings == second.embeddings
    assert len(calls) == 1  # replay never touched the transport


def test_fixture_file_has_no_headers_and_carries_meta(tmp_path):
    live = CohereClient(
        Mode.LIVE,
        fixtures_dir=tmp_path,
        transport=lambda url, p: _embed_response(),
        record_meta={"mode": "synthetic", "note": "test"},
    )
    live.embed(["hello"], model="m", input_type="search_query")

    paths = list(tmp_path.glob("embed/*.json"))
    assert len(paths) == 1
    fixture = json.loads(paths[0].read_text())
    assert set(fixture) == {"meta", "request", "response"}
    assert fixture["meta"]["mode"] == "synthetic"
    assert fixture["meta"]["endpoint"] == "embed"
    assert "authorization" not in paths[0].read_text().lower()


def test_record_can_be_disabled(tmp_path):
    live = CohereClient(
        Mode.LIVE, fixtures_dir=tmp_path, transport=lambda url, p: _embed_response(), record=False
    )
    live.embed(["hello"], model="m", input_type="search_query")
    assert list(tmp_path.rglob("*.json")) == []


# --- response parsing ---


def test_embed_length_mismatch_is_an_error(tmp_path):
    live = CohereClient(
        Mode.LIVE, fixtures_dir=tmp_path, transport=lambda url, p: _embed_response(n=1)
    )
    with pytest.raises(ApiError, match="vectors"):
        live.embed(["a", "b"], model="m", input_type="search_query")


def test_rerank_parses_results(tmp_path):
    response = {"results": [{"index": 2, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.4}]}
    live = CohereClient(Mode.LIVE, fixtures_dir=tmp_path, transport=lambda url, p: response)
    hits = live.rerank("q", ["a", "b", "c"], model="m", top_n=2)
    assert [(h.index, h.score) for h in hits] == [(2, 0.9), (0, 0.4)]


def test_chat_parses_v2_content_blocks_and_citations(tmp_path):
    response = {
        "message": {
            "role": "assistant",
            "content": [{"type": "text", "text": "Answer "}, {"type": "text", "text": "[d#000]."}],
            "citations": [{"start": 0, "end": 6, "text": "Answer", "sources": [{"type": "document", "id": "d#000"}]}],
        }
    }
    live = CohereClient(Mode.LIVE, fixtures_dir=tmp_path, transport=lambda url, p: response)
    result = live.chat([{"role": "user", "content": "q"}], model="m", documents=[{"id": "d#000", "data": {}}])
    assert result.text == "Answer [d#000]."
    assert result.citations[0]["sources"][0]["id"] == "d#000"


def test_chat_only_sends_citation_options_with_documents(tmp_path):
    seen = {}

    def transport(url, payload):
        seen.update(payload)
        return {"message": {"content": [{"type": "text", "text": "x"}], "citations": []}}

    live = CohereClient(Mode.LIVE, fixtures_dir=tmp_path, transport=transport, record=False)
    live.chat([{"role": "user", "content": "q"}], model="m")
    assert "citation_options" not in seen
    live.chat([{"role": "user", "content": "q"}], model="m", documents=[{"id": "d", "data": {}}])
    assert seen["citation_options"] == {"mode": "fast"}
    seen.clear()
    live.chat(
        [{"role": "user", "content": "q"}], model="m",
        documents=[{"id": "d", "data": {}}], citation_mode=None,
    )
    assert "citation_options" not in seen


def test_payload_determined_errors_record_and_replay(tmp_path):
    def failing_transport(url, payload):
        raise ApiError(422, '{"error_type":"NO_VALID_RESPONSE_GENERATED"}')

    live = CohereClient(Mode.LIVE, fixtures_dir=tmp_path, transport=failing_transport)
    with pytest.raises(ApiError):
        live.chat([{"role": "user", "content": "q"}], model="m")

    replay = CohereClient(Mode.REPLAY, fixtures_dir=tmp_path)
    with pytest.raises(ApiError, match="NO_VALID_RESPONSE_GENERATED"):
        replay.chat([{"role": "user", "content": "q"}], model="m")


def test_transient_errors_are_not_recorded(tmp_path):
    def failing_transport(url, payload):
        raise ApiError(429, "rate limited")

    live = CohereClient(Mode.LIVE, fixtures_dir=tmp_path, transport=failing_transport)
    with pytest.raises(ApiError):
        live.chat([{"role": "user", "content": "q"}], model="m")
    assert list(tmp_path.rglob("*.json")) == []
