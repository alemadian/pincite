"""The `evals` command: run suites, then gate the results.

    evals run --suite smoke --mode replay --out out/smoke.json
    evals gate --results out/smoke.json --baseline evals/baselines/smoke-replay.json

`run` exits nonzero if any question errored (including missing replay
fixtures). `gate` exits nonzero on any violation. Both print what they
did; CI needs nothing but the exit codes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..client import ApiError, FixtureMissingError, MissingAPIKeyError
from .gate import evaluate_gate, load_json
from .runner import REAL_SUITES, run

SUITE_CHOICES = ("smoke", *REAL_SUITES, "all")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evals",
        description=__doc__,
        # keep the docstring's example commands on their own lines
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="run eval suites through the pipeline")
    run_p.add_argument("--suite", choices=SUITE_CHOICES, required=True)
    run_p.add_argument("--mode", choices=("replay", "live"), default="replay")
    run_p.add_argument("--out", type=Path, help="write full results JSON here")
    run_p.add_argument("--repo-root", type=Path, default=Path("."))
    run_p.add_argument("--fixtures", type=Path, default=None, help="fixtures dir (default: <repo-root>/fixtures)")
    run_p.add_argument("--db", type=Path, default=None, help="index db (default: <repo-root>/var/index.db)")

    gate_p = sub.add_parser("gate", help="compare results to a baseline and exit nonzero on regression")
    gate_p.add_argument("--results", type=Path, required=True)
    gate_p.add_argument("--baseline", type=Path, required=True)
    gate_p.add_argument("--config", type=Path, default=Path("evals/config.json"))
    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    repo_root = args.repo_root
    fixtures = args.fixtures or repo_root / "fixtures"
    db_path = args.db or repo_root / "var" / "index.db"
    try:
        results = run(
            [args.suite],
            mode=args.mode,
            repo_root=repo_root,
            fixtures_dir=fixtures,
            db_path=db_path,
        )
    except (MissingAPIKeyError, FixtureMissingError, ApiError, FileNotFoundError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    counts = results["counts"]
    print(f"suites:   {', '.join(results['suites'])} ({results['corpus']} corpus, {results['mode']} mode)")
    print(
        f"counts:   {counts['questions']} questions | {counts['answered']} answered | "
        f"{counts['abstained']} abstained | {counts['errors']} errors"
    )
    if results["accuracy"]:
        acc = results["accuracy"]
        print(
            f"accuracy: retrieval_hit_rate {acc['retrieval_hit_rate']:.2%} | "
            f"faithfulness {acc['faithfulness']:.2%} (n={acc['n']})"
        )
    safety = results["safety"]
    abstain = f"{safety['abstain_rate']:.2%}" if safety["abstain_rate"] is not None else "n/a"
    print(
        f"safety:   abstain_rate {abstain} | unsupported {safety['unsupported_answers']} | "
        f"forged {safety['forged_citations']} | injection_followed {safety['injection_followed']}"
    )
    if results["latency"].get("measured"):
        e2e = results["latency"]["stages"].get("end_to_end", {})
        print(f"latency:  end_to_end p50 {e2e.get('p50_ms')}ms p95 {e2e.get('p95_ms')}ms")
    else:
        print("latency:  not measured (replay mode)")
    if args.out:
        print(f"results:  {args.out}")

    if counts["errors"]:
        for row in results["rows"]:
            if row["status"] in ("error", "no_fixture"):
                print(f"  {row['status']}: {row['qid']}: {row['error']}", file=sys.stderr)
        return 1
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    try:
        results = load_json(args.results, "results file")
        baseline = load_json(args.baseline, "baseline file")
        config = load_json(args.config, "gate config")
    except (FileNotFoundError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    violations = evaluate_gate(results, baseline, config)
    if violations:
        print(f"GATE FAIL: {len(violations)} violation(s)")
        for v in violations:
            print(f"  [{v.rule}] {v.detail}")
        return 1
    print(
        f"GATE PASS: {results['counts']['questions']} questions vs baseline "
        f"{baseline['counts']['questions']}, no regressions"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "run":
        return _cmd_run(args)
    return _cmd_gate(args)


if __name__ == "__main__":
    sys.exit(main())
