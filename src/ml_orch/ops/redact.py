"""Scrub untrusted text before it reaches diagnostics."""

import os
import re
from collections.abc import Iterable, Mapping
from typing import Any

_MASK = "[REDACTED]"
_NAMES = r"(?:credential|handoff|cookie|signed[_-]?url|refresh[_-]?token|client[_-]?secret|access[_-]?token|token|password|api[_-]?key|secret|authorization|private[_-]?key|ML_ORCH_DRIVE_JSON|ML_ORCH_STORAGE_TOKEN)"
_KEY = re.compile(rf"(?:^|[_-]){_NAMES}$", re.IGNORECASE)
_PATTERN = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"
    r"|ML_ORCH_DRIVE_JSON[\"']?\s*[:=]\s*[\s\S]*"
    r"|\bBasic\s+[A-Za-z0-9+/=]{6,}"
    r"|\bBearer\s+[^\s,\"']+"
    r"|(?<![\w])(?:ya29\.|1//|hf_|ghp_|github_pat_|sk-|AIza)[\w./+=~-]+"
    rf"|{_NAMES}[\"']?\s*[:=]\s*(?:\"(?:\\.|[^\"\\])*\"|'[^']*'|(?:Bearer|Basic)\s+\S+|[^\s&,;]+)"
    rf"|--?{_NAMES}\s+(?:\"[^\"]*\"|'[^']*'|[^\s]+)"
    r"|[a-z][a-z0-9+.-]*://[^\s/]+@[^\s/]+",
    re.IGNORECASE,
)
_FLAG = re.compile(rf"(?:^|\s)--?{_NAMES}(?:\s|=|$)", re.IGNORECASE)
_PEM_MARKER = re.compile(r"-----(BEGIN|END) [A-Z0-9 -]*PRIVATE KEY-----", re.IGNORECASE)


class SecretRedactor:
    def __init__(self, extra_secrets: Iterable[str] = ()):
        self._values = set(filter(None, extra_secrets))

    def register_environment(self) -> None:
        self.register(
            *(
                v
                for k, v in os.environ.items()
                if len(v) >= 6
                and v.strip().lower()
                not in {"0", "1", "true", "false", "yes", "no", "none", "null"}
                and detect_suspicious_secrets({k: v})
            )
        )

    def register(self, *values: str) -> None:
        self._values.update(filter(None, values))

    def redact_text(self, text: str) -> str:
        for value in sorted(self._values, key=len, reverse=True):
            text = text.replace(value, _MASK)
        return _PATTERN.sub(_MASK, text)

    def redact_log_chunk(self, text: str, in_pem_block: bool) -> tuple[str, bool]:
        """Mask complete log lines, carrying PEM state across fetches."""
        lines = []
        for line in text.splitlines(keepends=True):
            mask = in_pem_block
            for marker in _PEM_MARKER.finditer(line):
                in_pem_block = marker[1].upper() == "BEGIN"
                mask = True
            if mask:
                line = _MASK + ("\n" if line.endswith("\n") else "")
            lines.append(line)
        return self.redact_text("".join(lines)), in_pem_block

    def redact_data(self, obj: Any) -> Any:
        if isinstance(obj, Mapping):
            return {
                k: _MASK
                if re.search(_NAMES, str(k), re.IGNORECASE)
                else self.redact_data(v)
                for k, v in obj.items()
            }
        if isinstance(obj, (tuple, list)):
            return [self.redact_data(v) for v in obj]
        return self.redact_text(obj) if isinstance(obj, str) else obj

    text = redact_text
    data = redact_data


def redact_text(text: str, extra_secrets: Iterable[str] = ()) -> str:
    return SecretRedactor(extra_secrets).redact_text(text)


def redact_data(obj: Any, extra_secrets: Iterable[str] = ()) -> Any:
    return SecretRedactor(extra_secrets).redact_data(obj)


def detect_suspicious_secrets(mapping: object) -> bool:
    if isinstance(mapping, Mapping):
        return any(
            _KEY.search(str(k))
            or detect_suspicious_secrets(k)
            or (
                not (
                    k == "credential_ref"
                    and isinstance(v, str)
                    and re.fullmatch(r"env:[A-Za-z_]\w*", v)
                )
                and detect_suspicious_secrets(v)
            )
            for k, v in mapping.items()
        )
    if isinstance(mapping, (tuple, list)):
        return any(map(detect_suspicious_secrets, mapping))
    return isinstance(mapping, str) and bool(
        _PATTERN.search(mapping) or _FLAG.search(mapping)
    )
