import io
import json
import sys
from pathlib import Path

import pytest

from ml_orch.cli.main import main
from ml_orch.ops.cleanup import CleanupStatus


def call(capsys, *args, code=0):
    assert main([*args, "--json"]) == code, capsys.readouterr()
    output = capsys.readouterr()
    assert not output.err
    data = json.loads(output.out)
    assert data["schema_version"] == "cli.v1"
    assert data["ok"] == (code == 0)
    assert set(data) == {
        "schema_version",
        "command",
        "data",
        "error",
        "warnings",
        "next_actions",
        "ok",
    }
    return data


def sample(tmp_path, monkeypatch, capsys, paid=False):
    monkeypatch.chdir(tmp_path)
    call(capsys, "init")
    if paid:
        path = Path("targets.json")
        data = json.loads(path.read_bytes())
        data["targets"]["offline"]["rates"] = {"CU": 1}
        path.write_text(json.dumps(data))


def human(monkeypatch, answer="y"):
    stream = io.StringIO(answer + "\n")
    monkeypatch.setattr(stream, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stdin", stream)
    monkeypatch.delenv("ML_ORCH_AGENT_MODE", raising=False)


def test_offline(tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys)
    assert call(capsys, "doctor")["data"]["ok"]
    plan = call(capsys, "plan", "job.json")["data"]
    assert plan == call(capsys, "plan", "job.json")["data"]
    assert not Path(".ml-orch").exists()
    assert not Path(".ml-orch-store").exists()
    args = (
        "run",
        "job.json",
        "--watch",
        "--agent-mode",
        "--interval-s",
        "0",
        "--idempotency-key",
        "once",
    )
    data = call(capsys, *args)["data"]
    assert data["attempt_state"] == "SUCCEEDED"
    track = data["track_id"]
    assert call(capsys, *args)["data"]["track_id"] == track
    root = Path(".ml-orch")

    def journals():
        return [
            (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(root.glob("*.wal"))
        ]

    before = journals()
    assert len(before) == 2
    assert call(capsys, "status")["data"]["summary"]["tracks"] == 1
    assert call(capsys, "status", "--state-dir", str(root))["data"]["live"]
    assert before == journals()
    first = call(capsys, "logs", track, "--max-bytes", "5", "--offset", "0")["data"]
    assert first["truncated"] and first["data"] == "mock:"
    second = call(
        capsys, "logs", track, "--max-bytes", "7", "--offset", str(first["next_offset"])
    )["data"]
    assert second["data"] == " inputs"
    assert call(capsys, "logs", track, "--tail-lines", "1")["data"]["truncated"]
    call(capsys, "advise", track)
    call(capsys, "reconcile", "--track", track)
    call(capsys, "cleanup", "--purge-cache", code=3)
    call(capsys, "conformance", "--builtin-mock")
    assert call(capsys, "agent-skill")["data"] == (
        Path(__file__).resolve().parents[2] / "docs/agent/SKILL.md"
    ).read_text(encoding="utf8")


def test_workflow(tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys)
    data = call(
        capsys, "workflow", "run", "workflow.json", "--watch", "--interval-s", "0"
    )["data"]
    assert data["status"] == "SUCCEEDED"
    key = call(capsys, "workflow", "run", "workflow.json")["data"]["workflow_id"]
    call(capsys, "workflow", "status", key)
    call(capsys, "workflow", "tick", key)
    call(capsys, "workflow", "stop", key)


def test_operations(tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys)
    key = call(capsys, "run", "job.json")["data"]["track_id"]
    assert (
        call(
            capsys,
            "policy",
            key,
            "--authorized-duration-s",
            "130",
            "--hard-deadline-s",
            "190",
        )["data"]["policy_rev"]
        == 1
    )
    call(capsys, "stop", key)
    call(capsys, "status", "--live")
    data = call(
        capsys,
        "resume",
        key,
        "--allow-restart-from-scratch",
        "--watch",
        "--interval-s",
        "0",
    )["data"]
    assert data["generation"] == 2
    assert call(capsys, "cleanup")["data"]["status"] == "CLEAN"


@pytest.mark.parametrize(
    ("status", "code"),
    [(CleanupStatus.UNKNOWN_NEEDS_CHECK, 2), (CleanupStatus.FAILED, 1)],
)
def test_cleanup_codes(tmp_path, monkeypatch, capsys, status, code):
    sample(tmp_path, monkeypatch, capsys)
    args = []
    if code == 1:
        human(monkeypatch)
        assert main(["cleanup", "--abandon-unknown", "missing"]) == 1
        assert json.loads(capsys.readouterr().out)["status"] == status.value
        return
    else:

        def unavailable(self):
            raise ConnectionError("inventory offline")

        monkeypatch.setattr(
            "ml_orch.providers.compute.mock.MockComputeProvider.list", unavailable
        )
    assert call(capsys, "cleanup", *args, code=code)["data"]["status"] == status.value


def test_grant(tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys, True)
    human(monkeypatch)
    assert main(["grant", "create", "job.json", "--max-spend", "1"]) == 0
    output = capsys.readouterr()
    assert "best-effort stop" in output.err
    key = json.loads(output.out)["grant_id"]
    assert call(capsys, "grant", "list")["data"][0]["grant_id"] == key
    call(capsys, "grant", "show", key)
    call(
        capsys,
        "run",
        "job.json",
        "--agent-mode",
        "--grant",
        key,
        "--watch",
        "--interval-s",
        "0",
    )
    assert call(capsys, "grant", "revoke", key)["data"]["revoked"]
    call(capsys, "run", "job.json", "--grant", key, code=3)


def test_relay(tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys, True)
    path = Path("workflow.json")
    cfg = json.loads(path.read_bytes())
    cfg["nodes"][1]["relay_after"] = "first"
    path.write_text(json.dumps(cfg))
    human(monkeypatch)
    assert (
        main(
            [
                "grant",
                "create",
                "workflow.json",
                "--allow-warm-reuse",
                "--max-spend",
                "1",
            ]
        )
        == 0
    )
    grant = json.loads(capsys.readouterr().out)["grant_id"]
    data = call(
        capsys,
        "workflow",
        "run",
        "workflow.json",
        "--watch",
        "--interval-s",
        "0",
        "--grant",
        grant,
        "--agent-mode",
    )["data"]
    assert data["status"] == "SUCCEEDED"
    leases = call(capsys, "status")["data"]["leases"]
    assert len(leases) == 1 and leases[0]["state"] == "RELEASED"
