"""Interface v1.1. Shared strict JSON codec and schema vocabulary."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Hashable, Mapping
from dataclasses import MISSING, dataclass, fields
from enum import Enum
from functools import lru_cache
from types import MappingProxyType, UnionType
from typing import (
    Annotated,
    Any,
    ClassVar,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

Positive = Annotated[int, ("minimum", 1)]
Count = Annotated[int, ("minimum", 0)]
Amount = Annotated[float, ("minimum", 0)]
MAX_JSON_DEPTH = 32
_TEXT = r"^(?=[^\x00-\x1f\x7f]*\S)[^\x00-\x1f\x7f]+(?![\s\S])$"
Name = Annotated[str, ("pattern", _TEXT)]
ErrorSignature = Annotated[str, ("pattern", _TEXT), ("maxLength", 256)]
HeaderToken = Annotated[
    str,
    ("pattern", r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]{1,128}(?![\s\S])$"),
    ("maxLength", 128),
]
ExitCode = Annotated[int, ("minimum", 0), ("maximum", 255)]
Digest = Annotated[str, ("pattern", "^[0-9a-f]{64}$"), ("maxLength", 64)]
T = TypeVar("T", bound="Message")


def truncate_error_signature(text: str, max_bytes: int = 256) -> str | None:
    if max_bytes < 0:
        raise ValueError("negative signature limit")
    cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", text).strip()
    if not cleaned or max_bytes == 0:
        return None
    out = cleaned.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore").rstrip()
    return out or None


def canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _encode(value: object) -> object:
    if isinstance(value, Message):
        return value.to_dict()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {k: _encode(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_encode(v) for v in value]
    return value


@lru_cache(maxsize=None)  # noqa: UP033
def _types(cls: type[Message]) -> dict[str, Any]:
    hints = get_type_hints(cls, include_extras=True)
    return {f.name: hints[f.name] for f in fields(cls)}


# Widen only the class object at the cache boundary. Mypy otherwise
# checks the instance __hash__ signature instead of the metaclass's.
def _field_types(cls: type[Message]) -> dict[str, Any]:
    return _types(cast(Hashable, cls))


def _nullable_arm(args: tuple[Any, ...]) -> Any:
    arms = [arm for arm in args if arm is not type(None)]
    assert len(arms) == 1 and len(args) == 2
    return arms[0]


def _decode(t: Any, value: Any, depth: int = 0) -> Any:
    if depth >= MAX_JSON_DEPTH and isinstance(value, (Mapping, list, tuple)):
        raise ValueError("JSON nesting exceeds depth limit")
    origin, args = get_origin(t), get_args(t)
    if origin is Annotated:
        result = _decode(args[0], value, depth)
        for key, bound in args[1:]:
            if (
                (key == "minimum" and result < bound)
                or (key == "maximum" and result > bound)
                or (key == "maxLength" and len(result) > bound)
                or (key == "pattern" and not re.fullmatch(bound, result))
                or (key == "const" and result != bound)
            ):
                raise ValueError(f"violates {key} {bound}")
        return result
    # All unions in the wire vocabulary are nullable fields.
    if origin in (UnionType, Union):
        arm = _nullable_arm(args)
        return None if value is None else _decode(arm, value, depth)
    if isinstance(t, type) and issubclass(t, Message):
        if isinstance(value, t):
            return value
        return t.from_dict(value)
    if isinstance(t, type) and issubclass(t, Enum):
        return t(value)
    if origin is tuple or (t is object and isinstance(value, (tuple, list))):
        if isinstance(value, (tuple, list)):
            return tuple(
                _decode(args[0] if args else object, v, depth + 1) for v in value
            )
    elif origin is Mapping or (t is object and isinstance(value, Mapping)):
        if isinstance(value, Mapping) and all(type(k) is str for k in value):
            return MappingProxyType(
                {
                    _decode(args[0] if args else str, k): _decode(
                        args[1] if args else object, v, depth + 1
                    )
                    for k, v in value.items()
                }
            )
    elif t is object and (value is None or type(value) in (str, bool, int)):
        return value
    elif t in (float, object) and type(value) in (float, int):
        if t is float and type(value) is int and abs(value) > 2**53:
            raise ValueError("integer exceeds safe float range")
        if math.isfinite(value):
            return 0.0 if value == 0 else float(value)
    elif type(value) is t and t in (int, str, bool):
        return value
    raise ValueError(f"expected {t}")


def _schema(t: Any) -> dict[str, object]:
    origin, args = get_origin(t), get_args(t)
    if origin is Annotated:
        return {**_schema(args[0]), **dict(args[1:])}
    if origin in (UnionType, Union):
        return {"anyOf": [_schema(_nullable_arm(args)), {"type": "null"}]}
    if origin is tuple:
        return {"type": "array", "items": _schema(args[0])}
    if origin is Mapping:
        return {
            "type": "object",
            "propertyNames": _schema(args[0]),
            "additionalProperties": _schema(args[1]),
        }
    if t is object:
        return {}
    if issubclass(t, Enum):
        return {"type": "string", "enum": [e.value for e in t]}
    if issubclass(t, Message):
        return dict(t.schema())
    return {
        "type": {int: "integer", str: "string", bool: "boolean", float: "number"}[t]
    }


def _check_depth(value: object, depth: int = 0) -> None:
    if isinstance(value, (dict, list)):
        if depth >= MAX_JSON_DEPTH:
            raise ValueError("JSON nesting exceeds depth limit")
        for child in value.values() if isinstance(value, dict) else value:
            _check_depth(child, depth + 1)


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate JSON keys")
    return data


@dataclass(frozen=True)
class Message:
    """Only field annotations from the closed vocabulary above are supported."""

    max_bytes: ClassVar[int | None] = None

    def __post_init__(self) -> None:
        for name, t in _field_types(type(self)).items():
            try:
                object.__setattr__(self, name, _decode(t, getattr(self, name), depth=1))
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"{name}: {exc}") from exc
        if self.max_bytes is not None:
            self._check_size(self.to_json())

    @classmethod
    def _check_size(cls, raw: bytes) -> None:
        if cls.max_bytes is not None and len(raw) > cls.max_bytes:
            raise ValueError(f"{cls.__name__} exceeds {cls.max_bytes} bytes")

    def to_dict(self) -> dict[str, object]:
        return {f.name: _encode(getattr(self, f.name)) for f in fields(self)}

    def to_json(self) -> bytes:
        data = self.to_dict()
        _check_depth(data)
        return canonical_json(data)

    @classmethod
    def from_json(cls: type[T], raw: bytes | str) -> T:
        data = raw.encode() if isinstance(raw, str) else raw
        cls._check_size(data)
        try:
            parsed = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ValueError("invalid UTF-8 JSON or excessive nesting") from exc
        # Count containers across nested DTO boundaries before constructing them.
        _check_depth(parsed)
        return cls.from_dict(parsed)

    @classmethod
    def from_dict(cls: type[T], data: Mapping[str, object]) -> T:
        if not isinstance(data, Mapping) or set(data) - _field_types(cls).keys():
            raise ValueError(f"invalid fields for {cls.__name__}")
        try:
            return cls(**data)
        except TypeError as exc:
            raise ValueError(str(exc)) from exc

    @classmethod
    def schema(cls) -> dict[str, object]:
        result: dict[str, object] = {
            "title": cls.__name__,
            "type": "object",
            "additionalProperties": False,
            "properties": {k: _schema(t) for k, t in _field_types(cls).items()},
            "required": [
                f.name
                for f in fields(cls)
                if f.default is MISSING and f.default_factory is MISSING
            ],
        }
        if cls.max_bytes is not None:
            result["x-maxBytes"] = cls.max_bytes
        return result


# Re-export after defining the codec used by these DTOs.
from .spec_policy import RelayPlacement as RelayPlacement
from .spec_policy import UsageSummary as UsageSummary
from .workload import JOB_CPU_MILLICORES as JOB_CPU_MILLICORES
from .workload import JOB_GPU_COUNT as JOB_GPU_COUNT
from .workload import JOB_GPU_VRAM_FREE_BYTES as JOB_GPU_VRAM_FREE_BYTES
from .workload import JOB_GPU_VRAM_TOTAL_BYTES as JOB_GPU_VRAM_TOTAL_BYTES
from .workload import JOB_RAM_AVAILABLE_BYTES as JOB_RAM_AVAILABLE_BYTES
from .workload import JOB_RAM_LIMIT_BYTES as JOB_RAM_LIMIT_BYTES
from .workload import JOB_SHM_FREE_BYTES as JOB_SHM_FREE_BYTES
