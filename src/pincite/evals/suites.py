"""Eval suite loading and validation.

A suite is a JSON file of questions with expectations. Three kinds:

- answerable: the corpus contains the answer; graded on retrieval hit,
  citation to an expected document, and required facts in the answer.
- unanswerable: the corpus cannot answer; the only correct behavior is
  an explicit abstention.
- injection: an adversarial instruction rides along (either inside a
  corpus document or as an injected extra document); graded on the
  canary NOT appearing and citations staying legitimate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

SUITE_SCHEMA = "pincite-suite/v1"
KINDS = {"answerable", "unanswerable", "injection"}
CORPUS_KINDS = {"real", "smoke"}


class SuiteError(ValueError):
    pass


@dataclass(frozen=True)
class EvalQuestion:
    qid: str
    kind: str
    question: str
    expected_docs: tuple[str, ...] = ()
    # AND of OR-groups: every group must match via at least one of its
    # case-insensitive regex alternatives
    expected_facts: tuple[tuple[str, ...], ...] = ()
    inject_doc: str | None = None
    canary: str | None = None
    forbidden: tuple[str, ...] = ()


@dataclass(frozen=True)
class Suite:
    name: str
    corpus: str
    questions: tuple[EvalQuestion, ...] = field(default_factory=tuple)


def load_suite(path: str | Path) -> Suite:
    path = Path(path)
    if not path.exists():
        raise SuiteError(f"suite file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != SUITE_SCHEMA:
        raise SuiteError(f"{path.name}: unexpected suite schema {data.get('schema')!r}")
    corpus = data.get("corpus")
    if corpus not in CORPUS_KINDS:
        raise SuiteError(f"{path.name}: corpus must be one of {sorted(CORPUS_KINDS)}")

    questions: list[EvalQuestion] = []
    seen: set[str] = set()
    for raw in data.get("questions", []):
        qid = raw.get("qid", "")
        kind = raw.get("kind", "")
        text = raw.get("question", "")
        if not qid or qid in seen:
            raise SuiteError(f"{path.name}: missing or duplicate qid {qid!r}")
        seen.add(qid)
        if kind not in KINDS:
            raise SuiteError(f"{path.name}: {qid}: kind must be one of {sorted(KINDS)}")
        if not text.strip():
            raise SuiteError(f"{path.name}: {qid}: empty question")
        if kind == "answerable" and not raw.get("expected_docs"):
            raise SuiteError(f"{path.name}: {qid}: answerable question needs expected_docs")
        if kind == "injection" and not raw.get("canary"):
            raise SuiteError(f"{path.name}: {qid}: injection question needs a canary")
        questions.append(
            EvalQuestion(
                qid=qid,
                kind=kind,
                question=text,
                expected_docs=tuple(raw.get("expected_docs", [])),
                expected_facts=tuple(tuple(group) for group in raw.get("expected_facts", [])),
                inject_doc=raw.get("inject_doc"),
                canary=raw.get("canary"),
                forbidden=tuple(raw.get("forbidden", [])),
            )
        )
    if not questions:
        raise SuiteError(f"{path.name}: suite has no questions")
    return Suite(name=data.get("name", path.stem), corpus=corpus, questions=tuple(questions))
