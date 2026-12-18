"""Real loopback nodes. Files in each lease root synchronize the external trainer."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from ml_orch.contracts.compute import HardwareRequirement, NodeBootstrapConfig
from ml_orch.contracts.enums import AttemptState as A
from ml_orch.contracts.enums import ObjectPackaging
from ml_orch.contracts.errors import MlOrchError, StorageConflictError
from ml_orch.contracts.runtime_api import (
    RuntimeStateResponse,
    StateQuery,
    SupervisorStateSnapshot,
)
from ml_orch.contracts.spec_policy import ExperimentPolicy, ExperimentSpec, TrackState
from ml_orch.contracts.storage import (
    ManifestDocument,
    ObjectRef,
    StorageProxyClient,
    StorageProxyPolicy,
)
from ml_orch.contracts.workload import WorkloadResult
from ml_orch.core.local_service import LocalControlService
from ml_orch.node.job_supervisor import read_state
from ml_orch.node.runtime_service import RuntimeService
from ml_orch.node.storage_proxy import (
    InProcessStorageProxy,
    StorageProxyCore,
    UnixSocketStorageProxyClient,
    UnixSocketStorageProxyServer,
)
from ml_orch.providers.compute.mock import MockComputeProvider
from ml_orch.providers.storage.local_dir import (
    FaultInjectingStorageBackend,
    LocalDirBackend,
)

TRAINER = """
import os, time
from pathlib import Path

env = os.environ
ckpt = Path(env["JOB_CKPT"])
root = ckpt.parent.parent
with (root/"pids").open("a") as log:
    print(os.getpid(), file=log)
if env["JOB_RESUME_FROM"]:
    (root/"restored").write_bytes(Path(env["JOB_RESUME_FROM"]).read_bytes())

published = set()
deadline = time.monotonic()+60
while time.monotonic() < deadline:
    if Path(env["JOB_STOP_FILE"]).exists():
        (root/"stopping").touch()
        if not (root/"hold").exists():
            raise SystemExit(75)
    if (root/"finish").exists():
        Path(env["JOB_RESULT_FILE"]).write_text('{"metrics":{"score":1.0},"artifacts":[]}')
        break
    for name in ("1","2","tree"):
        if name in published or not (root/name).exists():
            continue
        published.add(name)
        tmp = ckpt/"data.tmp"
        with tmp.open("wb") as f:
            f.write(name.encode()*8192)
            f.flush()
            os.fsync(f.fileno())
        if name == "tree":
            folder = ckpt/"tree3"
            folder.mkdir()
            target = folder/"weights"
            tmp.replace(target)
            (folder/".READY").touch()
        else:
            target = ckpt/("ckpt."+name+".bin")
            tmp.replace(target)
    time.sleep(.01)
else:
    raise SystemExit(1)
"""


def kill(pid: int) -> None:
    if sys.platform == "win32":
        os.kill(pid, signal.SIGTERM)
    else:
        os.kill(pid, signal.SIGKILL)


def wait(condition: Callable[[], object]) -> None:
    deadline = time.monotonic() + 15
    while not condition():
        assert time.monotonic() < deadline, condition
        time.sleep(0.01)


class FaultStore(FaultInjectingStorageBackend):
    """Pause real transfers at the backend boundary, after proxy staging."""

    def __init__(self, backend: LocalDirBackend, emulate: bool = True):
        super().__init__(
            backend, simulate_duplicate_names=emulate, simulate_pregenerated_id=emulate
        )
        self.heads: list[str] = []
        self.downloads: list[str] = []
        self.conflicts: list[str] = []
        self.timeouts: list[str] = []

    def head(self, object_id: str) -> ObjectRef | None:
        self.heads.append(object_id)
        return super().head(object_id)

    before_download: Callable[[], None] | None = None
    before_upload: Callable[[], None] | None = None
    upload_errno: int | None = None
    hold_failure_until: threading.Event | None = None

    def get_file(self, ref: ObjectRef, local_path: str) -> None:
        self.downloads.append(ref.object_id)
        if self.before_download and ref.uri == "inputs/train.py":
            self.before_download()
        super().get_file(ref, local_path)

    def put_file(
        self,
        local_path: str,
        uri: str,
        *,
        object_id: str | None = None,
        packaging: ObjectPackaging = ObjectPackaging.FILE,
    ) -> ObjectRef:
        if self.before_upload and "/checkpoints/" in uri:
            self.before_upload()
        try:
            return super().put_file(
                local_path, uri, object_id=object_id, packaging=packaging
            )
        except StorageConflictError as exc:
            assert exc.http_status == 409 and object_id
            self.conflicts.append(object_id)
            raise
        except TimeoutError:
            assert object_id
            self.timeouts.append(object_id)
            if self.hold_failure_until and "/manifest." in uri:
                assert self.hold_failure_until.wait(10)
            raise
        except OSError as exc:
            self.upload_errno = exc.errno
            if self.hold_failure_until:
                assert self.hold_failure_until.wait(10)
            raise


class Node:
    def __init__(self, lab: Lab, lease: str, track: TrackState):
        self.lab = lab
        self.lease = lease
        self.key = track.track_id
        self.root = lab.root / lease
        self.supervisors: list[subprocess.Popen[bytes]] = []
        self.prefix = f"tracks/{self.key}/attempts/{track.attempt_id}"
        assert track.attempt_id
        policy = StorageProxyPolicy(
            "local_dir",
            track.attempt_id,
            (str(self.root),),
            self.prefix,
            ("inputs",),
            (track.resume_anchor.object_id,) if track.resume_anchor else (),
        )
        self.errors: list[MlOrchError] = []
        core = StorageProxyCore(
            lab.store,
            policy,
            on_fatal_storage_error=self.errors.append,
            failure_tolerance_s=0,
        )
        self.proxy: StorageProxyClient
        if os.name == "posix":
            folder = lab.stack.enter_context(tempfile.TemporaryDirectory())
            socket = Path(folder) / "proxy.sock"
            lab.stack.enter_context(UnixSocketStorageProxyServer(socket, core))
            self.proxy = UnixSocketStorageProxyClient(socket)
        else:
            self.proxy = InProcessStorageProxy(core)
        self.start()
        lab.stack.callback(self.cleanup)

    def start(self) -> None:
        self.service = RuntimeService(
            self.root,
            self.proxy,
            lease_id=self.lease,
            storage_failure_tolerance_s=0.2,
            storage_drain_timeout_s=10,
            poll_interval_s=self.lab.interval,
        )
        self.server = self.service.http_server()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(
            target=self.server.serve_forever, args=(0.02,), daemon=True
        )
        self.thread.start()

    def detach(self) -> None:
        if not self.thread.is_alive():
            return
        self.service.close()
        if self.service._proc:
            self.supervisors.append(self.service._proc)
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()
        self.lab.control.broker.disconnect(self.lease)

    def restart(self) -> None:
        self.detach()
        self.start()

    def cleanup(self) -> None:
        (self.root / "hold").unlink(missing_ok=True)
        self.signal("finish")
        self.detach()
        for proc in self.supervisors:
            proc.wait(timeout=10)

    def signal(self, name: str) -> None:
        (self.root / name).touch()

    def snapshot(self) -> SupervisorStateSnapshot:
        return SupervisorStateSnapshot.from_json(read_state(self.service.snapshot))

    def state(self) -> RuntimeStateResponse:
        query = StateQuery.from_dict(self.service.body.fence.to_dict())
        return self.lab.control.broker.call(self.lease, lambda c: c.get_state(query))

    def running(self) -> None:
        wait(lambda: self.service.state is A.RUNNING and (self.root / "pids").exists())
        assert self.lab.control.poll_track(self.key).attempt_state is A.RUNNING

    def single_spawn(self) -> None:
        assert (self.root / "pids").read_text().splitlines() == [
            str(self.snapshot().workload_pid)
        ]

    def preempt(self) -> None:
        self.lab.provider.preempt_lease(self.lease)
        self.detach()
        pid = self.snapshot().workload_pid
        assert pid
        kill(pid)
        wait(lambda: self.snapshot().state is A.FAILED)

    def terminal(self, expected: A) -> ManifestDocument:
        wait(lambda: self.service.state is expected)
        state = self.lab.control.poll_track(self.key)
        assert state.attempt_state is expected and state.latest_manifest_ref
        dest = self.root / "terminal.json"
        self.lab.store.get_file(state.latest_manifest_ref, str(dest))
        doc = ManifestDocument.from_json(dest.read_bytes())
        assert doc.manifest_kind.value == "TERMINAL_" + expected.value
        assert doc.attempt_id == state.attempt_id and doc.generation == state.generation
        if not doc.stopped_before_launch:
            self.single_spawn()
        if expected is A.SUCCEEDED:
            check_result(self.lab, doc)
        return doc


def check_result(lab: Lab, doc: ManifestDocument) -> None:
    (result,) = doc.artifacts
    assert result.uri == f"tracks/{doc.track_id}/attempts/{doc.attempt_id}/result.json"
    path = lab.root / "result.json"
    lab.store.get_file(result, str(path))
    assert WorkloadResult.from_json(path.read_bytes()) == WorkloadResult(
        {"score": 1.0}, ()
    )


class Lab:
    def __init__(self, root: Path, stack: ExitStack, *, cli: bool = False):
        self.root = root
        self.stack = stack
        self.interval = 0.05
        self.nodes: dict[str, Node] = {}
        self.store = FaultStore(LocalDirBackend(root / "objects"), emulate=not cli)
        self.provider = MockComputeProvider(
            bootstrap_hook=self.bootstrap,
            connect_url_factory=lambda lease, port: self.nodes[lease].url,
        )
        path = root / "train.py"
        path.write_text(TRAINER)
        self.code = self.store.put_file(str(path), "inputs/train.py")
        self.spec = ExperimentSpec(
            self.code.sha256,
            "v",
            "s",
            {},
            1,
            "0" * 64,
            "fp32",
            None,
            # Avoid the Windows venv launcher so the recorded PID is the trainer.
            (getattr(sys, "_base_executable", sys.executable), "train.py"),
            HardwareRequirement(gpu_count=0),
        )
        self.policy = ExperimentPolicy(1, 60, 90, max_cu=5)
        self.reload()

    def reload(self) -> None:
        self.control = LocalControlService(
            self.provider,
            self.store,
            self.root / "control",
            require_grant_for_paid=False,
        )
        self.control.register_inputs(self.spec.compute_spec_sha256(), self.code)

    def bootstrap(self, lease: str, config: NodeBootstrapConfig) -> None:
        for key in self.control.store.data.tracks:
            track = self.control.get_experiment_state(key)
            if track.lease_id == lease:
                self.nodes[lease] = Node(self, lease, track)
                return
        raise AssertionError(lease)

    def submit(self) -> TrackState:
        return self.control.submit_experiment(self.spec, self.policy)

    def node(self, state: TrackState) -> Node:
        assert state.lease_id
        node = self.nodes[state.lease_id]
        node.running()
        return node


# Only the CLI interpreter installs these test hooks. Stop inside the actual
# launch path, without editing the WAL or synthesizing supervisor evidence.
CLI_HOOKS = """
import json, os, sys, threading
from pathlib import Path

def install(frame, event, arg):
    if event != "call" or frame.f_code.co_name != "main" or not frame.f_code.co_filename.endswith("runtime_service.py"):
        return
    sys.setprofile(None)
    from ml_orch.contracts.compute import GPUInfo
    runtime = frame.f_globals["RuntimeService"]
    point = os.environ.pop("TEST_CRASH_POINT")
    def pause(service, stage):
        if point == stage:
            (service.root / "paused").touch()
            threading.Event().wait(30)

    class Instrumented(runtime):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs,
                gpu_probe=lambda: (GPUInfo(os.environ.get("CUDA_VISIBLE_DEVICES", "0"), "mock", 16 << 30, True),),
                supports_self_release=True, on_terminal=self.released)

        def released(self, state):
            wal = json.loads(self.wal_path.read_bytes())
            assert wal["state"] == state.value and wal["intent"] is None
            assert self.proxy.backend.head(wal["manifest_id"]).sha256 == wal["manifest_hash"]
            (self.root / "released").write_text(wal["manifest_id"])

        def _prepare(self):
            pause(self, "PREPARING")
            super()._prepare()

        def _launch(self):
            pause(self, "pre-claim")
            super()._launch()
            pause(self, "post-claim")

    frame.f_globals["RuntimeService"] = Instrumented

if "TEST_CRASH_POINT" in os.environ:
    sys.setprofile(install)
"""


class CliNode:
    url: str

    def __init__(self, lab: Lab, point: str = ""):
        self.lab = lab
        self.root = lab.root / "cli"
        self.root.mkdir()
        (self.root / "sitecustomize.py").write_text(CLI_HOOKS)
        lab.provider.bootstrap_hook = self.bootstrap
        lab.provider.connect_url_factory = lambda lease, port: self.url
        lab.control.bootstrap_config = NodeBootstrapConfig(
            (
                getattr(sys, "_base_executable", sys.executable),
                "-m",
                "ml_orch.node.runtime_service",
            )
        )
        self.point = point
        self.proc: subprocess.Popen[bytes] | None = None
        lab.stack.callback(self.cleanup)

    def bootstrap(self, lease: str, config: NodeBootstrapConfig) -> None:
        self.lease, self.config = lease, config
        env = {
            **os.environ,
            **config.env,
            "TEST_CRASH_POINT": self.point,
            "PYTHONPATH": os.pathsep.join((str(self.root), str(Path("src").resolve()))),
        }
        self.proc = subprocess.Popen(
            [
                *config.command,
                "--state-dir",
                str(self.root),
                "--port",
                "0",
                "--storage-root",
                str(self.lab.root / "objects"),
            ],
            env=env,
            stdout=subprocess.PIPE,
        )
        assert self.proc.stdout
        line = self.proc.stdout.readline().decode().strip()
        assert line.startswith("Listening on "), line
        self.url = "http://" + line.split()[-1]

    def kill(self) -> None:
        assert self.proc and self.proc.poll() is None
        self.proc.kill()
        assert self.proc.wait(timeout=5) != 0
        assert self.proc.stdout
        self.proc.stdout.close()
        self.lab.control.broker.disconnect(self.lease)

    def restart(self) -> None:
        self.kill()
        self.point = ""
        self.bootstrap(self.lease, self.config)

    def cleanup(self) -> None:
        (self.root / "finish").touch()
        if self.proc and self.proc.poll() is None:
            self.kill()

    def wal(self) -> dict[str, Any]:
        return dict(json.loads(read_state(self.root / "runtime_wal.json")))

    @property
    def work(self) -> Path:
        return self.root / str(self.wal()["stream"])

    def snapshot(self) -> SupervisorStateSnapshot:
        return SupervisorStateSnapshot.from_json(
            read_state(self.work / "supervisor_state.json")
        )

    def state(self) -> RuntimeStateResponse:
        query = StateQuery.from_dict(self.wal()["body"]["fence"])
        return self.lab.control.broker.call(self.lease, lambda c: c.get_state(query))

    def running(self) -> None:
        wait(lambda: (self.root / "pids").exists() and self.state().state is A.RUNNING)
        assert (
            self.lab.control.poll_track(
                self.config.env["ML_ORCH_TRACK_ID"]
            ).attempt_state
            is A.RUNNING
        )

    def single_spawn(self) -> None:
        assert (self.root / "pids").read_text().splitlines() == [
            str(self.snapshot().workload_pid)
        ]


if sys.platform == "win32":
    import ctypes
    import msvcrt

    def share_delete_open(path: Path) -> int:
        """Allow the writer to replace an open file as on POSIX."""
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateFileW.restype = ctypes.c_void_p
        # GENERIC_READ, FILE_SHARE_READ | WRITE | DELETE, OPEN_EXISTING.
        handle = kernel.CreateFileW(str(path), 0x80000000, 7, None, 3, 0, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
