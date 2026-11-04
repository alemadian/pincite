import json
import re

import pytest

from pincite import cli as pincite_cli
from pincite.cli import main as pincite_main
from pincite.client import ApiError, CohereClient, Mode
from pincite.config import PipelineConfig
from pincite.evals import runner
from pincite.evals.cli import main as evals_main


def test_evals_run_smoke_replay_exits_zero_and_writes_results(repo_root, tmp_path, capsys):
    out = tmp_path / "smoke.json"
    rc = evals_main([
        "run", "--suite", "smoke", "--mode", "replay",
        "--repo-root", str(repo_root), "--out", str(out),
    ])
    assert rc == 0
    results = json.loads(out.read_text())
    assert results["accuracy"]["retrieval_hit_rate"] == 1.0
    assert "0 errors" in capsys.readouterr().out


def test_evals_gate_passes_against_committed_baseline(repo_root, tmp_path, capsys):
    out = tmp_path / "smoke.json"
    assert evals_main([
        "run", "--suite", "smoke", "--mode", "replay",
        "--repo-root", str(repo_root), "--out", str(out),
    ]) == 0
    rc = evals_main([
        "gate", "--results", str(out),
        "--baseline", str(repo_root / "evals" / "baselines" / "smoke-replay.json"),
        "--config", str(repo_root / "evals" / "config.json"),
    ])
    assert rc == 0
    assert "GATE PASS" in capsys.readouterr().out


def test_evals_gate_fails_on_doctored_regression(repo_root, tmp_path, capsys):
    baseline_path = repo_root / "evals" / "baselines" / "smoke-replay.json"
    doctored = json.loads(baseline_path.read_text())
    doctored["accuracy"]["retrieval_hit_rate"] = 0.5
    doctored["accuracy"]["faithfulness"] = 0.5
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(doctored))
    rc = evals_main([
        "gate", "--results", str(bad), "--baseline", str(baseline_path),
        "--config", str(repo_root / "evals" / "config.json"),
    ])
    assert rc == 1
    assert "GATE FAIL" in capsys.readouterr().out


def test_evals_gate_missing_file_is_usage_error(repo_root, tmp_path):
    rc = evals_main([
        "gate", "--results", str(tmp_path / "absent.json"),
        "--baseline", str(repo_root / "evals" / "baselines" / "smoke-replay.json"),
        "--config", str(repo_root / "evals" / "config.json"),
    ])
    assert rc == 2


def test_evals_gate_corrupt_file_is_usage_error(repo_root, tmp_path, capsys):
    truncated = tmp_path / "truncated.json"
    truncated.write_text('{"schema": "pincite-eval-results/v1", "counts": ')
    rc = evals_main([
        "gate", "--results", str(truncated),
        "--baseline", str(repo_root / "evals" / "baselines" / "smoke-replay.json"),
        "--config", str(repo_root / "evals" / "config.json"),
    ])
    assert rc == 2  # a usage error, not the exit code of a gate failure
    assert "results file is not valid JSON" in capsys.readouterr().err


def test_evals_run_real_suite_without_index_is_usage_error(repo_root, tmp_path, capsys):
    rc = evals_main([
        "run", "--suite", "golden_qa", "--mode", "replay",
        "--repo-root", str(repo_root), "--db", str(tmp_path / "absent.db"),
    ])
    assert rc == 2
    assert "pincite index" in capsys.readouterr().err


def test_evals_run_client_error_while_building_pipeline_is_usage_error(
    repo_root, tmp_path, capsys, monkeypatch
):
    # the smoke corpus is embedded while the pipeline is built, outside the
    # per-question error rows, so a client failure there must exit cleanly
    # with a message instead of a traceback
    rc = evals_main([
        "run", "--suite", "smoke", "--mode", "replay",
        "--repo-root", str(repo_root), "--fixtures", str(tmp_path / "empty"),
    ])
    assert rc == 2
    assert "no replay fixture" in capsys.readouterr().err

    def api_unreachable(*args, **kwargs):
        raise ApiError(0, "network is unreachable")

    monkeypatch.setattr(runner, "build_smoke_pipeline", api_unreachable)
    rc = evals_main(["run", "--suite", "smoke", "--mode", "replay", "--repo-root", str(repo_root)])
    assert rc == 2
    assert "Cohere API error 0" in capsys.readouterr().err


def test_evals_rejects_unknown_suite(repo_root):
    with pytest.raises(SystemExit) as exc:
        evals_main(["run", "--suite", "nonsense", "--repo-root", str(repo_root)])
    assert exc.value.code == 2


def test_pincite_verify_passes_on_committed_corpus(repo_root, capsys):
    rc = pincite_main(["--repo-root", str(repo_root), "verify"])
    assert rc == 0
    assert "verified" in capsys.readouterr().out


def test_pincite_ask_without_index_reports_cleanly(repo_root, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no var/index.db here
    rc = pincite_main(["ask", "anything"])
    assert rc == 2
    assert "pincite index" in capsys.readouterr().err


def test_help_keeps_usage_examples_on_their_own_lines(capsys):
    # the module docstrings double as --help text; argparse's default
    # formatter reflows them and runs the example commands together
    for main, example in (
        (pincite_main, "\n    pincite verify\n"),
        (evals_main, "\n    evals run --suite smoke --mode replay --out out/smoke.json\n"),
    ):
        with pytest.raises(SystemExit) as exc:
            main(["--help"])
        assert exc.value.code == 0
        assert example in capsys.readouterr().out


def test_help_ask_example_replays_offline(repo_root, tmp_path):
    # `pincite --help` shows an ask example and says ask defaults to replay,
    # so the example must answer from recorded fixtures instead of missing
    question = re.search(r'pincite ask "([^"]+)"', pincite_cli.__doc__).group(1)
    client = CohereClient(Mode.REPLAY, fixtures_dir=repo_root / "fixtures")
    db = tmp_path / "index.db"
    runner.index_corpus(
        client, PipelineConfig(), manifest_path=repo_root / "corpus" / "manifest.json", db_path=db
    )
    result = runner.build_real_pipeline(client, PipelineConfig(), db).ask(question)
    assert not result.answer.abstained
    assert result.answer.cited_ids
