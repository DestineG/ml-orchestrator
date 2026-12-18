"""Scrub untrusted text before it reaches diagnostics."""

import re
from collections.abc import Iterable, Mapping
from typing import Any

_MASK = "[REDACTED]"
_NAMES = r"(?:refresh[_-]?token|client[_-]?secret|access[_-]?token|token|password|api[_-]?key|secret|authorization|private[_-]?key|ML_ORCH_DRIVE_JSON|ML_ORCH_STORAGE_TOKEN)"
_KEY = re.compile(rf"(?:^|[_-]){_NAMES}$", re.IGNORECASE)
_PATTERN = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"
    r"|ML_ORCH_DRIVE_JSON[\"']?\s*[:=]\s*[\s\S]*"
    r"|\bBearer\s+[^\s,\"']+"
    r"|(?<![\w])(?:ya29\.|1//|hf_|ghp_|github_pat_|sk-|AIza)[\w./+=~-]+"
    rf"|{_NAMES}[\"']?\s*[:=]\s*(?:\"(?:\\.|[^\"\\])*\"|'[^']*'|Bearer\s+\S+|[^\s&,;]+)"
    rf"|--?{_NAMES}\s+(?:\"[^\"]*\"|'[^']*'|[^\s]+)"
    r"|https?://[^\s/]+@[^\s/]+",
    re.IGNORECASE,
)
_FLAG = re.compile(rf"(?:^|\s)--?{_NAMES}(?:\s|=|$)", re.IGNORECASE)


class SecretRedactor:
    def __init__(self, extra_secrets: Iterable[str] = ()):
        self._values = set(filter(None, extra_secrets))

    def register(self, *values: str) -> None:
        self._values.update(filter(None, values))

    def redact_text(self, text: str) -> str:
        for value in sorted(self._values, key=len, reverse=True):
            text = text.replace(value, _MASK)
        return _PATTERN.sub(_MASK, text)

    def redact_data(self, obj: Any) -> Any:
        if isinstance(obj, Mapping):
            return {
                self.redact_text(str(k)): _MASK
                if _KEY.search(str(k))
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
