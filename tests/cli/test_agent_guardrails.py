import json
import time
from dataclasses import replace
from pathlib import Path

import pytest

from ml_orch.cli.main import main
from ml_orch.ops.runner import OrchestratorApp

from .test_cli import call, human, sample


@pytest.mark.parametrize("mode", ["pipe", "flag", "env"])
def test_no_self_approval(tmp_path, monkeypatch, capsys, mode):
    sample(tmp_path, monkeypatch, capsys, True)
    if mode != "pipe":
        human(monkeypatch)
    if mode == "env":
        monkeypatch.setenv("ML_ORCH_AGENT_MODE", "1")
    flags = ["--agent-mode"] if mode == "flag" else []
    assert main([*flags, "grant", "create", "job.json"]) == 3
    assert "[y/N]" not in capsys.readouterr().err
    call(capsys, *flags, "grant", "create", "job.json", code=3)
    call(capsys, "grant", "create", "job.json", "--yes", code=4)
    for parts in (["run", "job.json"], ["workflow", "run", "workflow.json"]):
        data = call(capsys, *parts, *flags, code=3)
        assert data["data"]["plan"] == call(capsys, "plan", parts[-1])["data"]
        assert "grant create" in data["next_actions"][0]
    assert not Path(".ml-orch").exists()


@pytest.mark.parametrize(
    "bad", ["expired", "wrong_target", "exhausted", "revoked", "scope"]
)
def test_invalid_grant(tmp_path, monkeypatch, capsys, bad):
    sample(tmp_path, monkeypatch, capsys, True)
    svc = OrchestratorApp().service
    grant = svc.create_grant(
        billing_scope="other" if bad == "scope" else "mock:CU",
        allowed_targets=("other",) if bad == "wrong_target" else ("offline",),
        max_spend=0.01 if bad == "exhausted" else 10,
        expires_at_s=time.time() + (-1 if bad == "expired" else 1000),
        acknowledged_best_effort_stop=True,
    )
    if bad == "revoked":
        svc.revoke_grant(grant.grant_id)
    call(capsys, "run", "job.json", "--grant", grant.grant_id, "--agent-mode", code=3)
    assert not svc.list_tracks()


def test_redaction(tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys)
    secret = "UNIQUE_SENTINEL_83624"
    monkeypatch.setenv("ML_ORCH_STORAGE_TOKEN", secret)

    def fail(*args):
        print(secret)
        raise RuntimeError(secret)

    with monkeypatch.context() as patch:
        patch.setattr(OrchestratorApp, "doctor", fail)
        assert secret not in json.dumps(call(capsys, "doctor", code=1))
        assert main(["doctor"]) == 1
        assert secret not in str(capsys.readouterr())
    key = call(capsys, "run", "job.json")["data"]["track_id"]
    app = OrchestratorApp()
    state = app.service.get_experiment_state(key)
    from ml_orch.contracts.enums import EventKind

    app.service.broker.emit(key, EventKind.STORAGE_WARNING, secret)
    app.publish(replace(state, target_id=secret))
    for file in ("events.jsonl", "live_snapshot.json"):
        assert secret not in Path(".ml-orch", file).read_text()


def test_bad_json(tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys)
    for text in ('{"a":NaN}', '{"a":1,"a":2}'):
        Path("job.json").write_text(text)
        call(capsys, "plan", "job.json", code=4)


def test_paid_replay_with_all_funds_reserved(tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys, True)
    human(monkeypatch)
    assert main(["grant", "create", "job.json"]) == 0
    grant = json.loads(capsys.readouterr().out)["grant_id"]
    args = [
        "run",
        "job.json",
        "--grant",
        grant,
        "--idempotency-key",
        "request-1",
        "--agent-mode",
    ]
    track = call(capsys, *args)["data"]["track_id"]
    assert call(capsys, *args)["data"]["track_id"] == track
    assert len(call(capsys, "status")["data"]["leases"]) == 1
    call(capsys, "run", "job.json", "--grant", grant, code=3)


def test_human_single_prompt_and_plan_binding(tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys, True)
    human(monkeypatch)
    assert main(["run", "job.json"]) == 3
    capsys.readouterr()
    path = Path("job.json")
    job = json.loads(path.read_bytes())
    job["policy"]["max_cu"] = 1
    path.write_text(json.dumps(job))
    assert main(["run", "job.json", "--watch", "--interval-s", "0"]) == 0
    result = capsys.readouterr()
    assert result.err.count("[y/N]") == 1
    grant = call(capsys, "grant", "list")["data"][0]
    assert not grant["allow_warm_reuse"]
    job["seed"] = 42
    path.write_text(json.dumps(job))
    call(capsys, "run", "job.json", "--grant", grant["grant_id"], code=3)


def test_interrupted_watch(tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys)

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(OrchestratorApp, "watch_workflow", interrupt)
    result = call(capsys, "run", "job.json", "--watch", code=1)
    assert result["data"]["tracks"]
    assert "workflow tick" in result["next_actions"][0]
    assert "workflow stop" in result["next_actions"][1]


def test_auto_resume_uses_existing_grant(tmp_path, monkeypatch, capsys):
    from unittest.mock import Mock

    from ml_orch.contracts.enums import AttemptState

    sample(tmp_path, monkeypatch, capsys, True)
    human(monkeypatch)
    assert (
        main(["grant", "create", "job.json", "--allow-resume", "--max-spend", "2"]) == 0
    )
    grant = json.loads(capsys.readouterr().out)["grant_id"]
    track = call(capsys, "run", "job.json", "--grant", grant)["data"]["track_id"]
    app = OrchestratorApp()
    svc = app.service
    lost = replace(svc.get_experiment_state(track), attempt_state=AttemptState.LOST)
    resume = Mock()
    monkeypatch.setattr(svc, "resume_experiment", resume)
    app.try_resume(lost)
    resume.assert_not_called()
    anchored = replace(lost, resume_anchor=svc.store.snapshot(track)[0].code_ref)
    app.try_resume(anchored)
    resume.assert_called_once_with(track, grant_id=grant)
    svc.revoke_grant(grant)
    app.try_resume(anchored)
    assert resume.call_count == 1


def test_transient_error(tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys)

    def refuse(*args):
        raise RuntimeError("429 busy")

    monkeypatch.setattr(OrchestratorApp, "doctor", refuse)
    call(capsys, "doctor", code=5)
