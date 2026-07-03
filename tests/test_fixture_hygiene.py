"""Hygiene checks over the COMMITTED fixtures directory.

These run against the repo's real fixtures, so a live-recorded fixture
that ever leaked a credential-shaped string would fail CI. Patterns are
deliberately specific (long token-like values), because corpus text
inside chat requests legitimately contains words like "bearer" in API
examples quoted from Cohere's docs.
"""

import json
import re

from pincite.client import iter_fixture_paths

BEARER_TOKEN_RE = re.compile(r"(?i)bearer\s+[A-Za-z0-9_\-]{20,}")
SK_TOKEN_RE = re.compile(r"\bsk-[A-Za-z0-9]{16,}")
SECRET_KEY_NAMES = {"authorization", "x-api-key", "api_key", "api-key", "apikey", "cohere_api_key"}


def _walk_keys(value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from _walk_keys(v)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_keys(item)


def _fixtures(repo_root):
    paths = list(iter_fixture_paths(repo_root / "fixtures"))
    assert paths, "no fixtures committed; run scripts/make_synthetic_fixtures.py"
    return paths


def test_every_fixture_declares_its_provenance(repo_root):
    for path in _fixtures(repo_root):
        fixture = json.loads(path.read_text())
        assert fixture["meta"]["mode"] in ("synthetic", "live"), path.name
        assert fixture["meta"]["endpoint"] == path.parent.name, path.name
        if fixture["meta"]["mode"] == "synthetic":
            assert "NOT real" in fixture["meta"]["note"], path.name


def test_no_fixture_contains_credential_shaped_content(repo_root):
    for path in _fixtures(repo_root):
        raw = path.read_text()
        assert not BEARER_TOKEN_RE.search(raw), path.name
        assert not SK_TOKEN_RE.search(raw), path.name
        fixture = json.loads(raw)
        for key in _walk_keys(fixture["request"]):
            assert key.lower() not in SECRET_KEY_NAMES, f"{path.name}: key {key!r}"
        for key in _walk_keys(fixture["response"]):
            assert key.lower() not in SECRET_KEY_NAMES, f"{path.name}: key {key!r}"


def test_fixtures_store_request_and_outcome_only(repo_root):
    # an outcome is either a response body or a recorded payload-determined
    # API error; never both, never anything else (headers in particular)
    for path in _fixtures(repo_root):
        fixture = json.loads(path.read_text())
        assert set(fixture) in ({"meta", "request", "response"}, {"meta", "request", "error"}), path.name
        if "error" in fixture:
            assert set(fixture["error"]) == {"status", "detail"}, path.name
