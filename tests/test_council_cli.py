"""`wsbench council run|list|show|export` offline (WSB_LLM=mock, both API keys removed, no measurement)."""
import io
import json
import os
import subprocess
import sys

import pytest

from wsbench import cli
from wsbench.assist import openrouter
from wsbench.council import export, store

FABLE, SOL, NEON = openrouter.DEFAULT_ROLES.values()


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("WSB_HOME", str(tmp_path))
    monkeypatch.setenv("WSB_LLM", "mock")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def test_council_cli_runs_lists_shows_and_exports(tmp_path, capsys, monkeypatch):
    idea = tmp_path / "idea.txt"
    idea.write_text("Rotating the residual stream after converting LayerNorm is a symmetry.\n", encoding="utf-8")
    out = tmp_path / "record.json"
    assert cli.main(["council", "run", str(idea), "--model", "neox-tiny", "--no-execute", "--json", str(out)]) == 0
    printed = capsys.readouterr().out
    record = json.loads(out.read_text("utf-8"))
    assert record["schema"] == "wsbench.council/1" and record["status"] == "done" and record["run"] is None
    assert record["request"]["execute"] is False and record["request"]["model"] == "neox-tiny"
    assert printed.startswith(f"council {record['council_id']}\n") and "decision by chairman" in printed
    assert store.load(record["council_id"]) == record

    monkeypatch.setattr(sys, "stdin", io.StringIO("Permuting MLP neurons is a symmetry."))
    assert cli.main(["council", "run", "-", "--model", "neox-tiny", "--no-execute", "--members", f"{SOL}, {NEON}",
                     "--light", "", "--chairman", NEON, "--budget", "0.5", "--json", "-"]) == 0
    captured = capsys.readouterr()
    second = json.loads(captured.out)                                   # --json - keeps standard output parseable
    assert second["request"]["members"] == [SOL, NEON] and second["request"]["chairman"] == NEON
    assert second["request"]["budget_usd"] == 0.5 and second["light"] == [] and "decision by" in captured.err

    assert cli.main(["council", "list", "--limit", "5"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == [second["council_id"], record["council_id"]]
    assert cli.main(["council", "show", "latest", "--brief"]) == 0
    assert capsys.readouterr().out == export.brief(second) + "\n"
    assert cli.main(["council", "show", record["council_id"], "--brief", "--prose"]) == 0
    assert record["decision"]["text"] in capsys.readouterr().out
    assert cli.main(["council", "show", record["council_id"], "--json", "-"]) == 0
    assert json.loads(capsys.readouterr().out) == record
    assert cli.main(["council", "show", record["council_id"], "--rows"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows == export.rows(record) and len(rows) == 8
    assert cli.main(["council", "show", record["council_id"]]) == 0
    assert capsys.readouterr().out.startswith(f"council {record['council_id']} on neox-tiny: done")

    target = tmp_path / "all.ndjson"
    assert cli.main(["council", "export", "--all", "--out", str(target)]) == 0
    exported = [json.loads(line) for line in target.read_text("utf-8").splitlines()]
    assert [r["council_id"] for r in exported] == [record["council_id"], second["council_id"]]
    assert cli.main(["council", "export", "--all", "--rows"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == len(rows) + len(export.rows(second))
    assert cli.main(["council", "export", second["council_id"]]) == 0
    assert json.loads(capsys.readouterr().out) == second

    assert cli.main(["council", "show", "0" * 32]) == 1
    assert cli.main(["council", "export"]) == 1
    assert cli.main(["council", "export", "0" * 32]) == 1
    assert cli.main(["council", "run", str(idea), "--model", "modadd"]) == 1
    assert cli.main(["council", "run", str(tmp_path / "missing.txt")]) == 1
    assert "E_BAD_REQUEST" in capsys.readouterr().err


def test_council_cli_rejects_an_idea_that_is_not_utf8(tmp_path, capsys, monkeypatch):
    idea = tmp_path / "idea.txt"
    idea.write_bytes(b"Die Rotation des Residualstroms \xe4ndert nichts.\n")    # Latin-1, not UTF-8
    assert cli.main(["council", "run", str(idea), "--model", "neox-tiny", "--no-execute"]) == 1
    monkeypatch.setattr(sys, "stdin", io.StringIO("Die Rotation \udce4ndert nichts."))   # read with surrogateescape
    assert cli.main(["council", "run", "-", "--model", "neox-tiny", "--no-execute"]) == 1
    assert capsys.readouterr().err.count("the idea is not UTF-8 text") == 2
    assert store.CouncilTasks().list() == []                                  # no council was started


def test_council_cli_needs_no_web_server_modules(tmp_path):
    idea = tmp_path / "idea.txt"
    idea.write_text("An idea.", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("OPENROUTER_API_KEY", "ANTHROPIC_API_KEY")}
    env.update(WSB_HOME=str(tmp_path), WSB_LLM="mock")
    code = ("import sys\nfrom wsbench import cli\n"
            f"assert cli.main(['council', 'run', {str(idea)!r}, '--model', 'neox-tiny', '--no-execute']) == 0\n"
            "assert cli.main(['council', 'list']) == 0\n"
            "assert 'fastapi' not in sys.modules and 'torch' not in sys.modules\n")
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
