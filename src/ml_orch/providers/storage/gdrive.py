"""Google Drive v3 storage with resumable uploads and OAuth refresh."""

from __future__ import annotations

import configparser
import hashlib
import json
import os
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime
from http.client import HTTPResponse
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any, cast
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from ml_orch.contracts.enums import ObjectPackaging, StorageVisibility
from ml_orch.contracts.errors import (
    StorageAuthExpiredError,
    StorageConflictError,
    StorageIntegrityError,
    StorageRateLimitError,
    UnsupportedCapabilityError,
)
from ml_orch.contracts.storage import (
    ListedObject,
    ListResult,
    ManifestDocument,
    ObjectRef,
    StorageCapabilities,
)

_FIELDS = "id,name,description,size,sha256Checksum,parents,appProperties"
_LIMIT_GB = 750.0
_BLOCK = 256 * 1024


@dataclass(repr=False)
class GoogleDriveCredentials:
    client_id: str
    client_secret: str
    refresh_token: str
    access_token: str = ""
    expires_at_s: float = 0.0
    token_uri: str = "https://oauth2.googleapis.com/token"
    _lock: threading.RLock = field(
        default_factory=threading.RLock, init=False, compare=False
    )

    @classmethod
    def from_rclone_conf(
        cls, path: str | Path, section: str = "gdrive"
    ) -> GoogleDriveCredentials:
        config = configparser.ConfigParser(interpolation=None)
        try:
            with Path(path).open(encoding="utf-8-sig") as stream:
                config.read_file(stream)
            remote = config[section]
            token = json.loads(remote["token"])
            expiry = token.get("expiry", "")
            # Go timestamps may have nanoseconds. Python 3.10 accepts microseconds.
            expiry = re.sub(r"\.(\d+)", lambda m: "." + m[1][:6].ljust(6, "0"), expiry)
            expires = (
                datetime.fromisoformat(expiry.replace("Z", "+00:00")).timestamp()
                if expiry
                else 0.0
            )
            return cls(
                remote["client_id"],
                remote["client_secret"],
                token.get("refresh_token", ""),
                token.get("access_token", ""),
                expires,
            )
        except (
            configparser.Error,
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
            OverflowError,
        ):
            raise ValueError("Invalid rclone OAuth configuration") from None


def _rate_limited(status: int, body: bytes) -> bool:
    if status == 429:
        return True
    if status != 403:
        return False
    try:
        reasons = json.loads(body)["error"]["errors"]
        return any(
            item["reason"] in ("rateLimitExceeded", "userRateLimitExceeded")
            for item in reasons
        )
    except (ValueError, KeyError, TypeError):
        return False


class GoogleDriveBackend:
    """One Drive folder. Quota warnings report (uploaded GB, limit GB) per instance."""

    def __init__(
        self,
        credentials: GoogleDriveCredentials,
        root_folder_id: str,
        *,
        api_base: str = "https://www.googleapis.com/drive/v3",
        upload_base: str = "https://www.googleapis.com/upload/drive/v3",
        proxy_url: str | None = None,
        chunk_size: int = 8 * 1024 * 1024,
        max_retries: int = 4,
        base_backoff_s: float = 1.0,
        quota_warning_threshold: float = 0.8,
        on_quota_warning: Callable[[float, float], None] | None = None,
    ) -> None:
        if chunk_size <= 0 or chunk_size % _BLOCK:
            raise ValueError("chunk_size must be a positive multiple of 256 KiB")
        if (
            max_retries < 0
            or base_backoff_s < 0
            or not 0 <= quota_warning_threshold <= 1
        ):
            raise ValueError("Invalid retry or quota setting")
        if not root_folder_id:
            raise ValueError("Missing Drive folder ID")
        self.namespace_id = root_folder_id
        self._credentials = credentials
        self._api = api_base.rstrip("/") + "/files"
        self._upload = upload_base.rstrip("/") + "/files"
        self._opener = (
            build_opener()
            if proxy_url is None
            else build_opener(ProxyHandler({"http": proxy_url, "https": proxy_url}))
        )
        self._chunk_size = chunk_size
        self._retries = max_retries
        self._backoff = base_backoff_s
        self._ids: deque[str] = deque()
        self._id_lock = threading.Lock()
        self._quota_lock = threading.Lock()
        self._uploads: deque[tuple[float, int]] = deque()
        self._total = 0
        self._threshold = quota_warning_threshold
        self._warning = on_quota_warning

    def capabilities(self) -> StorageCapabilities:
        return StorageCapabilities(
            backend_name="gdrive",
            visibility=StorageVisibility.REMOTE_DURABLE,
            supports_cas=False,
            supports_atomic_rename=False,
            allows_duplicate_names=True,
            supports_pregenerated_id=True,
            supports_resumable_upload=True,
            server_checksum_algo="sha256",
            daily_upload_limit_gb=_LIMIT_GB,
        )

    def _window(self, size: int = 0) -> int:
        with self._quota_lock:
            now = time.monotonic()
            while self._uploads and self._uploads[0][0] + 86400 <= now:
                self._total -= self._uploads.popleft()[1]
            if size:
                self._uploads.append((now, size))
                self._total += size
            return self._total

    @property
    def daily_upload_bytes(self) -> int:
        return self._window()

    def _get_access_token(self, force_refresh: bool = False) -> str:
        creds = self._credentials
        with creds._lock:
            if (
                not force_refresh
                and creds.access_token
                and creds.expires_at_s > time.time() + 120
            ):
                return creds.access_token
            if not creds.refresh_token:
                raise StorageAuthExpiredError()
            body = urlencode(
                {
                    "client_id": creds.client_id,
                    "client_secret": creds.client_secret,
                    "refresh_token": creds.refresh_token,
                    "grant_type": "refresh_token",
                }
            ).encode()
            with self._request("POST", creds.token_uri, body, oauth=True) as response:
                try:
                    payload = json.load(response)
                    token = payload["access_token"]
                    if (
                        not isinstance(token, str)
                        or not token
                        or not token.isprintable()
                    ):
                        raise StorageAuthExpiredError()
                    creds.expires_at_s = time.time() + float(
                        payload.get("expires_in", 3600)
                    )
                    creds.access_token = token
                    return token
                except (KeyError, TypeError, ValueError):
                    raise StorageAuthExpiredError() from None

    def _request(
        self,
        method: str,
        url: str,
        data: bytes | None = None,
        headers: dict[str, str] | None = None,
        *,
        oauth: bool = False,
    ) -> HTTPResponse:
        refreshed = False
        retries = 0
        while True:
            req = Request(url, data=data, headers=headers or {}, method=method)
            if not oauth:
                token = self._get_access_token()
                if not token.isascii() or not token.isprintable():
                    raise StorageAuthExpiredError()
                req.add_unredirected_header("Authorization", "Bearer " + token)
            try:
                return cast(HTTPResponse, self._opener.open(req, timeout=120))
            except HTTPError as error:
                status = error.code
                if status == 308 and method == "PUT":
                    return cast(HTTPResponse, error)
                with error:
                    body = error.read()
            if oauth and (status in (400, 401) or b"invalid_grant" in body):
                raise StorageAuthExpiredError()
            if status == 401:
                if refreshed:
                    raise StorageAuthExpiredError()
                with self._credentials._lock:
                    if token == self._credentials.access_token:
                        self._get_access_token(force_refresh=True)
                refreshed = True
                continue
            if status == 409:
                raise StorageConflictError()
            if status == 404:
                raise FileNotFoundError("Drive resource not found")
            limited = _rate_limited(status, body)
            if retries >= self._retries or not (limited or 500 <= status < 600):
                if limited:
                    raise StorageRateLimitError()
                raise OSError(f"Drive request failed (HTTP {status})")
            time.sleep(self._backoff * 2**retries)
            retries += 1

    def pregenerate_id(self) -> str:
        with self._id_lock:
            if not self._ids:
                with self._request(
                    "GET", self._api + "/generateIds?count=10&space=drive"
                ) as response:
                    ids = json.load(response)["ids"]
                if not ids:
                    raise OSError("Drive returned no IDs")
                self._ids.extend(ids)
            return self._ids.popleft()

    def put_file(
        self,
        local_path: str,
        uri: str,
        *,
        object_id: str | None = None,
        packaging: ObjectPackaging = ObjectPackaging.FILE,
    ) -> ObjectRef:
        metadata: dict[str, object] = {
            "name": uri.rsplit("/", 1)[-1],
            "description": uri,
            "parents": [self.namespace_id],
            "appProperties": {
                "ml_orch_managed": "1",
                "ml_orch_packaging": packaging.value,
            },
        }
        if object_id is not None:
            metadata["id"] = object_id
        with open(local_path, "rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            headers = {
                "Content-Type": "application/json",
                "X-Upload-Content-Length": str(size),
                "X-Upload-Content-Type": "application/octet-stream",
            }
            with self._request(
                "POST",
                self._upload + "?uploadType=resumable&fields=" + _FIELDS,
                json.dumps(metadata).encode(),
                headers,
            ) as response:
                session = response.headers.get("Location")
            if not session or urlsplit(session)[:2] != urlsplit(self._upload)[:2]:
                raise OSError("Invalid Drive upload session")
            digest = hashlib.sha256()
            offset = 0
            while True:
                chunk = stream.read(min(self._chunk_size, size - offset))
                end = offset + len(chunk)
                if size and not chunk:
                    raise StorageIntegrityError("Upload source truncated")
                headers = {
                    "Content-Type": "application/octet-stream",
                    "Content-Length": str(len(chunk)),
                }
                if size:
                    headers["Content-Range"] = f"bytes {offset}-{end - 1}/{size}"
                with self._request("PUT", session, chunk, headers) as response:
                    if response.status != 308:
                        digest.update(chunk)
                        result = json.load(response)
                        break
                    match = re.fullmatch(
                        r"bytes=0-(\d+)", response.headers.get("Range", "")
                    )
                    acknowledged = int(match[1]) + 1 if match else 0
                    if not offset < acknowledged <= end or acknowledged >= size:
                        raise StorageIntegrityError("Invalid Drive upload progress")
                    digest.update(chunk[: acknowledged - offset])
                    offset = acknowledged
                    stream.seek(offset)
            if (
                end != size
                or stream.read(1)
                or result.get("sha256Checksum") != digest.hexdigest()
                or str(result.get("size")) != str(size)
                or not result.get("id")
                or (object_id is not None and result["id"] != object_id)
            ):
                raise StorageIntegrityError()
        used_gb = self._window(size) / 1e9
        if self._warning and used_gb >= self._threshold * _LIMIT_GB:
            self._warning(used_gb, _LIMIT_GB)
        return ObjectRef(
            "gdrive", result["id"], uri, None, size, digest.hexdigest(), packaging
        )

    def _file_url(self, object_id: str) -> str:
        return self._api + "/" + quote(object_id, safe="")

    def head(self, object_id: str) -> ObjectRef | None:
        try:
            with self._request(
                "GET",
                self._file_url(object_id)
                + "?fields=id,name,description,size,sha256Checksum,trashed,parents,appProperties",
            ) as response:
                item = json.load(response)
        except FileNotFoundError:
            return None
        if item.get("trashed") or self.namespace_id not in item.get("parents", []):
            return None
        props = item.get("appProperties", {})
        uri = _extract_uri(item)
        if not uri:
            return None
        if item.get("id") != object_id or not item.get("sha256Checksum"):
            raise StorageIntegrityError()
        return ObjectRef(
            "gdrive",
            item["id"],
            uri,
            None,
            int(item["size"]),
            item["sha256Checksum"],
            _packaging(props),
        )

    def get_file(self, ref: ObjectRef, local_path: str) -> None:
        dest = Path(local_path)
        digest = hashlib.sha256()
        with (
            self._request(
                "GET", self._file_url(ref.object_id) + "?alt=media"
            ) as response,
            ExitStack() as cleanup,
        ):
            with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
                cleanup.callback(Path(tmp.name).unlink, missing_ok=True)
                while data := response.read(1024 * 1024):
                    digest.update(data)
                    tmp.write(data)
                if tmp.tell() != ref.size or digest.hexdigest() != ref.sha256:
                    raise StorageIntegrityError()
            os.replace(tmp.name, dest)
            cleanup.pop_all()

    def list(self, prefix: str) -> ListResult:
        folder = self.namespace_id.replace("\\", "\\\\").replace("'", "\\'")
        params = {
            "q": f"'{folder}' in parents and trashed = false",
            "fields": "nextPageToken,incompleteSearch,files(id,name,description,size,sha256Checksum,appProperties)",
        }
        items = []
        incomplete = False
        while True:
            with self._request("GET", self._api + "?" + urlencode(params)) as response:
                page = json.load(response)
            incomplete |= bool(page.get("incompleteSearch"))
            for item in page.get("files", []):
                props = item.get("appProperties", {})
                uri = _extract_uri(item)
                if uri and uri.startswith(prefix):
                    items.append(
                        ListedObject(
                            "gdrive",
                            item["id"],
                            uri,
                            None,
                            int(item["size"]),
                            item.get("sha256Checksum"),
                            _packaging(props),
                        )
                    )
            if not page.get("nextPageToken"):
                return ListResult(tuple(items), incomplete)
            params["pageToken"] = page["nextPageToken"]

    def delete(self, ref: ObjectRef) -> None:
        try:
            self._request("DELETE", self._file_url(ref.object_id)).close()
        except FileNotFoundError:
            pass

    def commit_manifest(
        self,
        prefix: str,
        doc: ManifestDocument,
        *,
        expected_version: str | None = None,
        object_id: str | None = None,
    ) -> ObjectRef:
        if expected_version is not None:
            raise UnsupportedCapabilityError()
        uri = f"{prefix.rstrip('/')}/manifest.{doc.attempt_id}.{doc.seq}.{uuid4().hex}.json"
        with TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.json"
            path.write_bytes(doc.to_json())
            return self.put_file(
                str(path), uri, object_id=object_id, packaging=ObjectPackaging.FILE
            )


def _extract_uri(item: dict[str, Any]) -> str | None:
    props = item.get("appProperties", {})
    if props.get("ml_orch_uri"):
        return str(props["ml_orch_uri"])
    if props.get("ml_orch_managed") == "1":
        desc = item.get("description")
        if isinstance(desc, str) and desc:
            return desc
    return None


def _packaging(props: dict[str, Any]) -> ObjectPackaging:
    return ObjectPackaging(props.get("ml_orch_packaging", ObjectPackaging.FILE.value))
