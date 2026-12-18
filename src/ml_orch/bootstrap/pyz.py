"""Deterministic, standard-library-only node runtime distribution."""

from __future__ import annotations

import base64
import hashlib
import io
import itertools
import json
import os
import re
import zlib
from dataclasses import dataclass
from functools import lru_cache
from importlib import metadata, resources
from pathlib import Path
from typing import Any, Literal
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo
from zipimport import zipimporter

import ml_orch
from ml_orch.contracts.runtime_api import PROTOCOL_VERSION

BootstrapMode = Literal["auto", "always", "system_only"]
_META = "ml_orch/_bundle_meta.json"
# Explicit allowlist: even a credential file with a .py extension stays local.
# compute/__init__.py re-exports MockComputeProvider.
_MODULES = {
    "": "__init__",
    "bootstrap/": "__init__ pyz",
    "contracts/": "__init__ compute enums errors runtime_api spec_policy storage workload",
    "ops/": "__init__ redact",
    "node/": "__init__ idle_guard input_cache job_supervisor resources runtime_service storage_proxy telemetry",
    "providers/": "__init__",
    "providers/compute/": "__init__ colab mock",
    "providers/storage/": "__init__ gdrive lan_http local_dir",
    "misc/": "__init__ batched_sweep lan_storage_server",
}
_FILES = {
    f"ml_orch/{prefix}{name}.py"
    for prefix, names in _MODULES.items()
    for name in names.split()
}


@dataclass(frozen=True)
class RuntimeBundle:
    data: bytes
    sha256: str
    version: str
    protocol_version: str
    file_count: int


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _version() -> str:
    embedded = resources.files(ml_orch).joinpath("_bundle_meta.json")
    if embedded.is_file():
        return str(json.loads(embedded.read_bytes())["version"])
    try:
        return metadata.version("ml-orchestrator")
    except metadata.PackageNotFoundError:
        project = Path(__file__).resolve().parents[3] / "pyproject.toml"
        match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', project.read_text("utf-8"))
        if not match:
            raise ValueError("missing project version") from None
        return match[1]


def build_runtime_bundle(source_root: Path | None = None) -> RuntimeBundle:
    """Read the installed package, or an explicit package, src or project directory."""
    if source_root is None:
        package = resources.files(ml_orch)
    else:
        package = source_root
        for candidate in (source_root / "src/ml_orch", source_root / "ml_orch"):
            if candidate.is_dir():
                package = candidate
                break
    files = {}
    for name in sorted(_FILES):
        entry = package
        for part in name.split("/")[1:]:
            entry = entry.joinpath(part)
            if isinstance(entry, Path) and entry.is_symlink():
                raise ValueError("unsafe runtime source")
        files[name] = entry.read_bytes()
    version = _version()
    meta = {
        "version": version,
        "protocol_version": PROTOCOL_VERSION,
        "files": {key: _digest(value) for key, value in files.items()},
    }
    files[_META] = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
    output = io.BytesIO()
    with ZipFile(output, "w") as archive:
        for name, content in sorted(files.items()):
            info = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)
    data = output.getvalue()
    return RuntimeBundle(data, _digest(data), version, PROTOCOL_VERSION, len(_FILES))


@lru_cache(maxsize=1)
def get_runtime_bundle() -> RuntimeBundle:
    return build_runtime_bundle()


def verify_bundle_bytes(data: bytes, expected_sha256: str) -> dict[str, Any]:
    if _digest(data) != expected_sha256:
        raise ValueError("runtime SHA-256 mismatch")
    try:
        with ZipFile(io.BytesIO(data)) as archive:
            if sorted(archive.namelist()) != sorted(_FILES | {_META}):
                raise ValueError("invalid runtime file list")
            meta = json.loads(archive.read(_META))
            if (
                not isinstance(meta, dict)
                or not isinstance(meta.get("version"), str)
                or not meta["version"]
                or meta.get("protocol_version") != PROTOCOL_VERSION
                or meta.get("files")
                != {name: _digest(archive.read(name)) for name in _FILES}
            ):
                raise ValueError("invalid runtime metadata")
            return meta
    except (BadZipFile, RuntimeError, EOFError, zlib.error) as exc:
        raise ValueError("invalid runtime archive") from exc


def current_runtime_bundle_sha256() -> str | None:
    expected = os.environ.get("ML_ORCH_RUNTIME_BUNDLE_SHA256")
    loader = ml_orch.__loader__
    if (
        expected
        and os.environ.get("PYTHONPATH", "").split(os.pathsep)[0].endswith(".pyz")
        and not isinstance(loader, zipimporter)
    ):
        raise ValueError("configured runtime bundle was not loaded")
    if isinstance(loader, zipimporter):
        with ZipFile(loader.archive) as archive:
            if expected is not None or _META in archive.namelist():
                data = Path(loader.archive).read_bytes()
                digest = _digest(data)
                verify_bundle_bytes(data, expected if expected is not None else digest)
                return digest
    if expected is not None and not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("invalid runtime SHA-256")
    return expected


def launch_bundle(
    mode: BootstrapMode, command: tuple[str, ...], bundle: RuntimeBundle | None
) -> RuntimeBundle | None:
    if mode == "system_only":
        return None
    if (
        mode == "auto"
        and not any(
            flag == "-m" and module.split(".")[0] == "ml_orch"
            for flag, module in itertools.pairwise(command)
        )
        and Path(command[0]).name not in ("ml_orch", "ml-orch")
    ):
        return None
    if bundle is not None:
        verify_bundle_bytes(bundle.data, bundle.sha256)
        return bundle
    return get_runtime_bundle()


def bundle_chunks(bundle: RuntimeBundle) -> list[str]:
    encoded = base64.b64encode(bundle.data).decode("ascii")
    return [encoded[i : i + 32768] for i in range(0, len(encoded), 32768)]


# Executed before ml_orch is available, under the provider's remote mutex.
REMOTE_CACHE = r"""
import base64, hashlib, os, re, stat, sys, tempfile
from pathlib import Path

def cached_bundle(root, digest, chunks=None, active=()):
    if sys.version_info < (3, 10) or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("unsupported runtime")
    directory = root / "runtime"
    if directory.resolve() != directory or directory.is_symlink() or os.pathsep in str(directory):
        raise ValueError("unsafe bundle directory")
    directory.mkdir(mode=0o700, exist_ok=True)
    directory.chmod(0o700)
    target = directory / ("ml_orch-" + digest[:16] + ".pyz")
    def verified(path):
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("unsafe bundle file")
        with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                               | getattr(os, "O_BINARY", 0)), "rb") as src:
            if not os.path.samestat(info, os.fstat(src.fileno())):
                raise ValueError("bundle replaced")
            if hashlib.sha256(src.read()).hexdigest() != digest:
                raise ValueError("corrupt bundle")
    try:
        verified(target)
    except FileNotFoundError:
        if chunks is None:
            return None
        fd, name = tempfile.mkstemp(dir=directory)
        temp = Path(name)
        try:
            with os.fdopen(fd, "wb") as out:
                for chunk in chunks:
                    out.write(base64.b64decode(chunk, validate=True))
                out.flush()
                os.fsync(out.fileno())
            verified(temp)
            temp.chmod(0o400)
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)
        old = [p for p in directory.iterdir()
               if re.fullmatch(r"ml_orch-[a-f0-9]{16}\.pyz", p.name)
               and p != target and not p.is_symlink() and p.is_file() and p.stat().st_nlink == 1]
        for stale in sorted(old, key=lambda p: p.stat().st_mtime_ns, reverse=True)[2:]:
            if str(stale) not in active:
                if os.name == "nt":
                    stale.chmod(0o600)
                stale.unlink()
    target.chmod(0o400)
    return str(target)

def bundle_command(cmd, path):
    if "-m" in cmd:
        idx = cmd.index("-m")
        module = cmd[idx+1]
        if module.startswith("ml_orch."):
            code = ("import sys,runpy;sys.path.insert(0," + repr(path)
                    + ");runpy.run_module(" + repr(module) + ",run_name='__main__',alter_sys=True)")
            return cmd[:idx] + ["-c", code] + cmd[idx+2:]
    return cmd

def inject_bundle(env, path, digest):
    if not path:
        raise ValueError("missing runtime bundle")
    previous = env.get("PYTHONPATH", os.environ.get("PYTHONPATH"))
    env["PYTHONPATH"] = path + (os.pathsep + previous if previous else "")
    env["ML_ORCH_RUNTIME_BUNDLE_SHA256"] = digest
"""
