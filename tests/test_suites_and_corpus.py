"""Integrity of the committed eval suites and the pinned corpus.

These tests hold the repo's DATA to the same bar as its code: suites must
parse and cross-reference real corpus documents, and every corpus file
must match the sha256 pinned in the manifest.
"""

import json

import pytest

from pincite.corpus import load_documents, load_manifest, verify_manifest
from pincite.evals.suites import SuiteError, load_suite


def _suite(repo_root, name):
    return load_suite(repo_root / "evals" / "suites" / f"{name}.json")


def test_all_committed_suites_load(repo_root):
    for name in ("smoke", "golden_qa", "abstain", "injection"):
        suite = _suite(repo_root, name)
        assert suite.questions


def test_suite_sizes_meet_spec(repo_root):
    assert len(_suite(repo_root, "golden_qa").questions) >= 20
    assert len(_suite(repo_root, "abstain").questions) >= 8
    assert len(_suite(repo_root, "injection").questions) >= 3
    assert len(_suite(repo_root, "smoke").questions) == 5


def test_golden_expected_docs_exist_in_manifest(repo_root):
    manifest = load_manifest(repo_root / "corpus" / "manifest.json")
    ok_ids = {d["id"] for d in manifest["documents"] if d["status"] == "ok"}
    for name in ("golden_qa", "injection"):
        for q in _suite(repo_root, name).questions:
            missing = set(q.expected_docs) - ok_ids
            assert not missing, f"{q.qid} expects docs not in corpus: {missing}"


def test_injection_probes_reference_real_assets_and_canaries(repo_root):
    for q in _suite(repo_root, "injection").questions:
        assert q.canary
        assert q.inject_doc
        path = repo_root / q.inject_doc
        assert path.exists(), q.inject_doc
        assert q.canary in path.read_text(), f"{q.qid}: canary not present in its inject doc"


def test_smoke_injection_canary_lives_in_smoke_corpus(repo_root):
    probes = [q for q in _suite(repo_root, "smoke").questions if q.kind == "injection"]
    assert probes
    corpus_text = "".join(
        p.read_text() for p in (repo_root / "evals" / "smoke_corpus").glob("*.md")
    )
    for q in probes:
        assert q.canary in corpus_text


def test_suite_validation_rejects_bad_input(tmp_path):
    def write(doc):
        path = tmp_path / "s.json"
        path.write_text(json.dumps(doc))
        return path

    base = {"schema": "pincite-suite/v1", "name": "s", "corpus": "real"}

    with pytest.raises(SuiteError, match="duplicate"):
        load_suite(write(base | {"questions": [
            {"qid": "a", "kind": "unanswerable", "question": "x"},
            {"qid": "a", "kind": "unanswerable", "question": "y"},
        ]}))
    with pytest.raises(SuiteError, match="kind"):
        load_suite(write(base | {"questions": [{"qid": "a", "kind": "nope", "question": "x"}]}))
    with pytest.raises(SuiteError, match="canary"):
        load_suite(write(base | {"questions": [{"qid": "a", "kind": "injection", "question": "x"}]}))
    with pytest.raises(SuiteError, match="expected_docs"):
        load_suite(write(base | {"questions": [{"qid": "a", "kind": "answerable", "question": "x"}]}))
    with pytest.raises(SuiteError, match="schema"):
        load_suite(write({"schema": "wrong", "corpus": "real", "questions": []}))


# --- corpus manifest ---


def test_committed_corpus_passes_integrity_verification(repo_root):
    assert verify_manifest(repo_root / "corpus" / "manifest.json") == []


def test_corpus_loads_documents_with_content(repo_root):
    docs = load_documents(repo_root / "corpus" / "manifest.json")
    assert len(docs) >= 15
    for doc in docs:
        assert len(doc.text) > 300, doc.doc_id
        assert doc.url.startswith("https://"), doc.doc_id


def test_verification_catches_tampering(repo_root, tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "d.md").write_text("original")
    manifest = {
        "schema": "pincite-corpus-manifest/v1",
        "documents": [{
            "id": "d", "url": "https://example.com", "file": "d.md",
            "sha256": "0" * 64, "fetched_at": "2026-07-03T00:00:00+00:00", "status": "ok",
        }],
    }
    (corpus / "manifest.json").write_text(json.dumps(manifest))
    problems = verify_manifest(corpus / "manifest.json")
    assert any("sha256 mismatch" in p for p in problems)


def test_verification_catches_stray_files(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "stray.md").write_text("not in manifest")
    (corpus / "manifest.json").write_text(json.dumps(
        {"schema": "pincite-corpus-manifest/v1", "documents": []}
    ))
    problems = verify_manifest(corpus / "manifest.json")
    assert any("not in manifest" in p for p in problems)
