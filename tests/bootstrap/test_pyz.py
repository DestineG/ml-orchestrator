"""Exercise the archive without a checkout or installed dependencies."""

import hashlib
import io
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from ml_orch.bootstrap.pyz import (
    build_runtime_bundle,
    get_runtime_bundle,
    verify_bundle_bytes,
)
from ml_orch.contracts.enums import IsolationMode, TrustLevel
from ml_orch.contracts.runtime_api import PROTOCOL_VERSION, HealthzResponse
from ml_orch.core.broker import HttpRuntimeClient
from ml_orch.node.runtime_service import RuntimeService


def test_deterministic_manifest(tmp_path: Path) -> None:
    bundle = build_runtime_bundle()
    assert bundle == build_runtime_bundle() == get_runtime_bundle()
    assert get_runtime_bundle() is get_runtime_bundle()
    assert hashlib.sha256(bundle.data).hexdigest() == bundle.sha256
    meta = verify_bundle_bytes(bundle.data, bundle.sha256)
    assert meta["protocol_version"] == PROTOCOL_VERSION == "1.1"
    assert len(meta["files"]) == bundle.file_count
    with ZipFile(io.BytesIO(bundle.data)) as archive:
        assert archive.namelist() == sorted(
            [*meta["files"], "ml_orch/_bundle_meta.json"]
        )
        for info in archive.infolist():
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            assert info.external_attr >> 16 == 0o644
            assert info.compress_type == ZIP_DEFLATED
            assert not any(
                x in info.filename
                for x in ("__pycache__", ".pyc", "tests", "cli/", "secret")
            )
        for name, digest in meta["files"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        archive.extractall(tmp_path)
    for extra in ("credentials.py", ".env", "test_demo.py", "secret.json"):
        (tmp_path / "ml_orch/node" / extra).write_text("private")
    assert build_runtime_bundle(tmp_path) == bundle


def test_bad_bundle() -> None:
    bundle = get_runtime_bundle()
    with pytest.raises(ValueError):
        verify_bundle_bytes(bundle.data, "0" * 64)
    with pytest.raises(ValueError):
        verify_bundle_bytes(bundle.data[:-1], bundle.sha256)
    buf = io.BytesIO()
    with ZipFile(io.BytesIO(bundle.data)) as src, ZipFile(buf, "w") as dst:
        for name in src.namelist():
            dst.writestr(
                name, b"changed" if name.endswith("idle_guard.py") else src.read(name)
            )
    with pytest.raises(ValueError):
        verify_bundle_bytes(buf.getvalue(), hashlib.sha256(buf.getvalue()).hexdigest())


def test_isolated_import_and_rebuild(tmp_path: Path) -> None:
    bundle = get_runtime_bundle()
    archive = tmp_path / "runtime.pyz"
    archive.write_bytes(bundle.data)
    # -I ignores PYTHONPATH, so explicitly admit only the archive.
    script = """
import os, sys
sys.path.insert(0, os.environ["PYTHONPATH"])
import ml_orch.node.runtime_service
import ml_orch.node.job_supervisor
import ml_orch.node.idle_guard
import ml_orch.providers.compute.colab
import ml_orch.providers.storage.gdrive
import ml_orch.providers.storage.lan_http
from ml_orch.bootstrap.pyz import build_runtime_bundle, current_runtime_bundle_sha256
assert ml_orch.__file__.startswith(sys.path[0])
assert current_runtime_bundle_sha256() == build_runtime_bundle().sha256 == sys.argv[1]
os.environ["ML_ORCH_RUNTIME_BUNDLE_SHA256"] = "0"*64
try:
    current_runtime_bundle_sha256()
except ValueError:
    pass
else:
    raise AssertionError("accepted wrong bundle")
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", script, bundle.sha256],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(archive),
            "ML_ORCH_RUNTIME_BUNDLE_SHA256": bundle.sha256,
        },
        check=True,
    )


@pytest.mark.parametrize("active", [True, False])
def test_health_header(monkeypatch: pytest.MonkeyPatch, active: bool) -> None:
    digest = get_runtime_bundle().sha256
    if active:
        monkeypatch.setenv("ML_ORCH_RUNTIME_BUNDLE_SHA256", digest)
    else:
        monkeypatch.delenv("ML_ORCH_RUNTIME_BUNDLE_SHA256", raising=False)
    response = HealthzResponse(
        (), IsolationMode.NONE, TrustLevel.L0, True, 0, 0, 0, 1, False, PROTOCOL_VERSION
    )
    with RuntimeService.http_server(
        SimpleNamespace(healthz=lambda: response)
    ) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            assert (
                HttpRuntimeClient(
                    base, expected_bundle_sha256=digest if active else None
                ).healthz()
                == response
            )
            monkeypatch.setenv("ML_ORCH_EXPECTED_BUNDLE_SHA256", "0" * 64)
            with pytest.raises(ConnectionError, match="SHA-256"):
                HttpRuntimeClient(base).healthz()
        finally:
            server.shutdown()
            thread.join()
