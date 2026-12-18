"""Deterministic input snapshots and namespace-scoped, verified upload cache."""

import hashlib
import json
import os
import stat
import tarfile
import tempfile
from collections.abc import Callable, Iterator, Sequence
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from ml_orch.config.loader import loads_strict_json
from ml_orch.config.schema import JobConfig
from ml_orch.contracts.enums import ObjectPackaging
from ml_orch.contracts.spec_policy import ExperimentSpec
from ml_orch.contracts.storage import ObjectRef
from ml_orch.core._locks import exclusive_file_lock
from ml_orch.core.local_service import Inputs
from ml_orch.core.targets import ExecutionTarget

_IGNORE = (
    ".git",
    "__pycache__",
    ".venv",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "*.pyc",
    ".env*",
    "*credentials*",
    "rclone.conf",
    ".mlorchignore",
    "*.wal",
    "input_upload_index.*",
    "input_staging",
    ".ml_orch",
    "runtime_credentials",
    "*.pem",
    "id_rsa",
    "id_ecdsa",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_ed25519",
)
_LOCKS = (
    "uv.lock",
    "poetry.lock",
    "Pipfile.lock",
    "requirements.lock",
    "requirements.txt",
    "pyproject.toml",
)


def _unsafe(path: Path) -> bool:
    try:
        st = path.lstat()
    except FileNotFoundError:
        return False
    return (
        stat.S_ISLNK(st.st_mode)
        or getattr(path, "is_junction", lambda: False)()
        or bool(
            getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        )
        or (stat.S_ISREG(st.st_mode) and st.st_nlink > 1)
    )


def _check(path: Path) -> None:
    if ".." in path.parts or _unsafe(path) or any(_unsafe(p) for p in path.parents):
        raise ValueError("unsafe input path")


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while data := stream.read(1024 * 1024):
            h.update(data)
    return h.hexdigest()


def _patterns(path: Path) -> list[str]:
    _check(path)
    return [
        p.strip().strip("/")
        for p in path.read_text(encoding="utf-8").splitlines()
        if p.strip() and not p.strip().startswith("#")
    ]


def pack_code_tar(
    source_path: Path, dest_tar: Path, *, ignore_patterns: Sequence[str] = ()
) -> tuple[Path, str, int]:
    source_path, dest_tar = Path(source_path), Path(dest_tar)
    _check(source_path)
    _check(dest_tar)
    if not source_path.exists() or source_path.resolve() == dest_tar.resolve():
        raise ValueError("missing or invalid source")
    root = source_path if source_path.is_dir() else source_path.parent
    ignore = root / ".mlorchignore"
    patterns = [*_IGNORE, *ignore_patterns]
    if ignore.exists() or ignore.is_symlink():
        patterns.extend(_patterns(ignore))
    files: dict[str, tuple[Path, os.stat_result]] = {}

    def collect(path: Path) -> None:
        name = path.relative_to(root).as_posix()
        if _unsafe(path) or "\\" in name or ":" in name or ".." in name.split("/"):
            raise ValueError("unsafe archive member")
        if path.resolve() == dest_tar.resolve() or any(
            fnmatchcase(value.lower(), pattern.lower())
            for value in (name, path.name)
            for pattern in patterns
        ):
            return
        if path.is_dir():
            for child in path.iterdir():
                collect(child)
        elif path.is_file():
            files[name] = path, path.lstat()
        else:
            raise ValueError("non-regular archive member")

    if source_path == root:
        for child in root.iterdir():
            collect(child)
    else:
        collect(source_path)
    if not files:
        raise ValueError("no packable files")
    dest_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest_tar, "w", format=tarfile.PAX_FORMAT) as archive:
        for name, (path, expected) in sorted(files.items()):
            info = tarfile.TarInfo(name)
            flags = (
                os.O_RDONLY
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_BINARY", 0)
                | getattr(os, "O_NONBLOCK", 0)
            )
            with os.fdopen(os.open(path, flags), "rb") as stream:
                actual = os.fstat(stream.fileno())
                if (
                    not stat.S_ISREG(actual.st_mode)
                    or actual.st_nlink != 1
                    or not os.path.samestat(expected, actual)
                ):
                    raise ValueError("unsafe archive member changed")
                info.size = actual.st_size
                archive.addfile(info, stream)
    return dest_tar, _digest(dest_tar), dest_tar.stat().st_size


class TargetInputs(dict[str, Inputs]):
    """Index by target ID. Only requested targets incur remote I/O."""

    def __init__(
        self, loaders: dict[str, Callable[[], Inputs]], digests: dict[str, Any]
    ):
        self.digests = digests
        super().__init__()
        self.loaders = loaders

    def __iter__(self) -> Iterator[str]:
        return iter(self.loaders)

    def __len__(self) -> int:
        return len(self.loaders)

    def __contains__(self, key: object) -> bool:
        return key in self.loaders

    def get(self, key: str, default: Any = None) -> Any:
        return self[key] if key in self.loaders else default

    def keys(self) -> Any:
        return self.loaders.keys()

    def items(self) -> Any:
        for key in self:
            self[key]
        return super().items()

    def values(self) -> Any:
        self.items()
        return super().values()

    def __missing__(self, key: str) -> Inputs:
        result = self.loaders[key]()
        self[key] = result
        return result


class InputPackager:
    def __init__(self, state_dir: str | Path):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.index = self.state_dir / "input_upload_index.json"
        self.staging = self.state_dir / "input_staging"
        self._prepared: dict[str, TargetInputs] = {}

    def ensure_uploaded(
        self,
        target: ExecutionTarget,
        local_path: Path,
        uri_prefix: str,
        *,
        packaging: ObjectPackaging,
        expected_digest: str | None = None,
    ) -> tuple[ObjectRef, bool]:
        local_path = Path(local_path)
        with (
            self.index.with_suffix(".lock").open("a+b") as handle,
            exclusive_file_lock(handle),
        ):
            _check(local_path)
            digest = _digest(local_path)
            if expected_digest and digest != expected_digest:
                raise ValueError("input changed after preparation")
            size = local_path.stat().st_size
            key = json.dumps([target.storage_namespace_id, digest, packaging.value])
            storage = target.storage
            index = (
                loads_strict_json(self.index.read_bytes())
                if self.index.exists()
                else {}
            )
            if key in index:
                ref = ObjectRef.from_dict(index[key])
                found = storage.head(ref.object_id)
                if (
                    found
                    and found.sha256 == digest
                    and found.size == size
                    and found.packaging == packaging
                    and found.backend == storage.capabilities().backend_name
                ):
                    return found, True
            ref = storage.put_file(
                str(local_path),
                f"{uri_prefix.rstrip('/')}/{digest}.{packaging.value}",
                packaging=packaging,
            )
            if ref.sha256 != digest or ref.size != size or ref.packaging != packaging:
                raise ValueError("uploaded input mismatch")
            index[key] = ref.to_dict()
            tmp = self.index.with_suffix(".tmp")
            try:
                with tmp.open("w", encoding="utf-8") as fp:
                    json.dump(index, fp, sort_keys=True)
                    fp.flush()
                    os.fsync(fp.fileno())
                os.replace(tmp, self.index)
            finally:
                tmp.unlink(missing_ok=True)
            return ref, False

    def prepare_spec_and_inputs(
        self, job: JobConfig, targets: Sequence[ExecutionTarget]
    ) -> tuple[ExperimentSpec, TargetInputs]:
        with (
            self.index.with_suffix(".lock").open("a+b") as handle,
            exclusive_file_lock(handle),
        ):
            return self._prepare(job, targets)

    @staticmethod
    def offline_digests(job: JobConfig) -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as tmp:
            pack = InputPackager(tmp)
            _, staged = pack.prepare_spec_and_inputs(job, ())
            return staged.digests

    def _prepare(
        self, job: JobConfig, targets: Sequence[ExecutionTarget]
    ) -> tuple[ExperimentSpec, TargetInputs]:
        self.staging.mkdir(exist_ok=True)
        source = Path(job.code_dir or job.code_file or "")
        if (job.code_file and not source.is_file()) or (
            job.code_dir and not source.is_dir()
        ):
            raise ValueError("code source does not match declared type")
        patterns = _patterns(Path(job.ignore_file)) if job.ignore_file else []

        def stage(
            item: object, code: bool = False
        ) -> ObjectRef | tuple[Path, ObjectPackaging, str]:
            if isinstance(item, ObjectRef):
                return item
            if not isinstance(item, (str, Path)):
                raise TypeError("invalid input")
            path = Path(item)
            _check(path)
            if not code and path.is_file():
                return path, ObjectPackaging.FILE, _digest(path)
            with tempfile.TemporaryDirectory(dir=self.staging) as tmp:
                archive, digest, _ = pack_code_tar(
                    path,
                    Path(tmp) / "data.tar",
                    ignore_patterns=patterns if code else (),
                )
                dest = self.staging / (digest + ".tar")
                _check(dest)
                if not dest.exists() or _digest(dest) != digest:
                    os.replace(archive, dest)
                return dest, ObjectPackaging.TAR, digest

        code = stage(source, True)
        assert isinstance(code, tuple)
        datasets = [stage(item) for item in job.datasets]
        weights = stage(job.initial_weights) if job.initial_weights else None
        lock = hashlib.sha256(b"").hexdigest()
        with tarfile.open(code[0]) as archive:
            members = set(archive.getnames())
            for name in _LOCKS:
                if job.code_file and (source.parent / name).is_file():
                    _check(source.parent / name)
                    lock = _digest(source.parent / name)
                    break
                if name in members:
                    stream = archive.extractfile(name)
                    assert stream is not None
                    lock = hashlib.sha256(stream.read()).hexdigest()
                    break
        if job.lock_file:
            _check(Path(job.lock_file))
            lock = _digest(Path(job.lock_file))
        digests = {
            "code": code[2],
            "lock": lock,
            "datasets": [
                v.sha256 if isinstance(v, ObjectRef) else v[2] for v in datasets
            ],
            "initial_weights": weights.sha256
            if isinstance(weights, ObjectRef)
            else weights[2]
            if weights
            else None,
        }
        spec = ExperimentSpec(
            code[2],
            job.dataset_version,
            job.split_version,
            job.hyperparameters,
            job.seed,
            lock,
            job.precision,
            weights.sha256
            if isinstance(weights, ObjectRef)
            else weights[2]
            if weights
            else None,
            job.entrypoint,
            job.hardware,
        )

        def resolve(target: ExecutionTarget) -> Inputs:
            def upload(
                item: ObjectRef | tuple[Path, ObjectPackaging, str],
            ) -> ObjectRef:
                if isinstance(item, ObjectRef):
                    return item
                path, kind, digest = item
                return self.ensure_uploaded(
                    target, path, "inputs", packaging=kind, expected_digest=digest
                )[0]

            return (
                upload(code),
                tuple(map(upload, datasets)),
                upload(weights) if weights else None,
            )

        def loader(target: ExecutionTarget) -> Callable[[], Inputs]:
            return lambda: resolve(target)

        inputs = TargetInputs({t.target_id: loader(t) for t in targets}, digests)
        self._prepared[spec.compute_spec_sha256()] = inputs
        return spec, inputs

    def target_input_resolver(
        self, spec: ExperimentSpec, target: ExecutionTarget
    ) -> Inputs:
        return self._prepared[spec.compute_spec_sha256()][target.target_id]
