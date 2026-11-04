"""The `pincite` command: verify the corpus, build the index, ask questions.

    pincite verify
    pincite index --mode live
    pincite ask "What is the embedding dimensionality of embed-english-v3.0?"

`index` and `ask` default to replay mode, which works offline once
fixtures exist; pass --mode live (with COHERE_API_KEY set) to hit the
API and record fixtures as a side effect.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .client import ApiError, CohereClient, FixtureMissingError, MissingAPIKeyError
from .config import PipelineConfig
from .corpus import verify_manifest
from .evals.runner import build_real_pipeline, index_corpus


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pincite",
        description=__doc__,
        # keep the docstring's example commands on their own lines
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("verify", help="check the pinned corpus against its manifest")

    index_p = sub.add_parser("index", help="chunk and embed the corpus into var/index.db")
    index_p.add_argument("--mode", choices=("replay", "live"), default="replay")

    ask_p = sub.add_parser("ask", help="ask one question through the full pipeline")
    ask_p.add_argument("question")
    ask_p.add_argument("--mode", choices=("replay", "live"), default="replay")
    return parser


def _cmd_verify(repo_root: Path) -> int:
    problems = verify_manifest(repo_root / "corpus" / "manifest.json")
    if problems:
        print(f"corpus FAILED verification ({len(problems)} problem(s)):")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("corpus verified: every file present and matching its pinned sha256")
    return 0


def _cmd_index(repo_root: Path, mode: str) -> int:
    client = CohereClient(mode, fixtures_dir=repo_root / "fixtures")
    n_docs, n_chunks = index_corpus(
        client,
        PipelineConfig(),
        manifest_path=repo_root / "corpus" / "manifest.json",
        db_path=repo_root / "var" / "index.db",
    )
    print(f"indexed {n_docs} documents into {n_chunks} chunks at {repo_root / 'var' / 'index.db'}")
    return 0


def _cmd_ask(repo_root: Path, question: str, mode: str) -> int:
    client = CohereClient(mode, fixtures_dir=repo_root / "fixtures")
    pipeline = build_real_pipeline(client, PipelineConfig(), repo_root / "var" / "index.db")
    result = pipeline.ask(question)
    print(result.answer.text)
    print()
    if result.answer.cited_ids:
        print(f"citations: {', '.join(result.answer.cited_ids)}")
    print(f"retrieved: {', '.join(rc.chunk.chunk_id for rc in result.retrieved) or '(none)'}")
    timings = ", ".join(f"{stage} {ms:.0f}ms" for stage, ms in result.timings_ms.items())
    print(f"timings:   {timings}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "verify":
            return _cmd_verify(args.repo_root)
        if args.command == "index":
            return _cmd_index(args.repo_root, args.mode)
        return _cmd_ask(args.repo_root, args.question, args.mode)
    except (MissingAPIKeyError, FixtureMissingError, ApiError, FileNotFoundError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
