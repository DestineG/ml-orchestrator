"""Interface v1.0-rc. Shared strict JSON codec and schema vocabulary."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, fields
from enum import Enum
from types import MappingProxyType, UnionType
from typing import (
    Annotated,
    Any,
    ClassVar,
    TypeVar,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

Positive = Annotated[int, ("minimum", 1)]
Count = Annotated[int, ("minimum", 0)]
Amount = Annotated[float, ("minimum", 0)]
Name = Annotated[str, ("pattern", r"\S")]
Digest = Annotated[str, ("pattern", "^[0-9a-f]{64}$"), ("maxLength", 64)]
T = TypeVar("T", bound="Message")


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


def _types(cls: type[Message]) -> dict[str, Any]:
    hints = get_type_hints(cls, include_extras=True)
    return {f.name: hints[f.name] for f in fields(cls)}


def _decode(t: Any, value: Any) -> Any:
    origin, args = get_origin(t), get_args(t)
    if origin is Annotated:
        result = _decode(args[0], value)
        for key, bound in args[1:]:
            if (
                (key == "minimum" and result < bound)
                or (key == "maximum" and result > bound)
                or (key == "maxLength" and len(result) > bound)
                or (key == "pattern" and not re.search(bound, result))
                or (key == "const" and result != bound)
            ):
                raise ValueError(f"violates {key} {bound}")
        return result
    # All unions in the wire vocabulary are nullable fields.
    if origin in (UnionType, Union):
        return None if value is None else _decode(args[0], value)
    if isinstance(t, type) and issubclass(t, Message):
        if isinstance(value, t):
            return value
        return t.from_dict(value)
    if isinstance(t, type) and issubclass(t, Enum):
        return t(value)
    if origin is tuple or (t is object and isinstance(value, (tuple, list))):
        if isinstance(value, (tuple, list)):
            return tuple(_decode(args[0] if args else object, v) for v in value)
    elif origin is Mapping or (t is object and isinstance(value, Mapping)):
        if isinstance(value, Mapping) and all(type(k) is str for k in value):
            return MappingProxyType(
                {k: _decode(args[1] if args else object, v) for k, v in value.items()}
            )
    elif t is object and (value is None or type(value) in (str, bool, int)):
        return value
    elif t in (float, object) and type(value) in (float, int):
        if math.isfinite(value):
            return float(value)
    elif type(value) is t and t in (int, str, bool):
        return value
    raise ValueError(f"expected {t}")


def _schema(t: Any) -> dict[str, object]:
    origin, args = get_origin(t), get_args(t)
    if origin is Annotated:
        return {**_schema(args[0]), **dict(args[1:])}
    if origin in (UnionType, Union):
        return {"anyOf": [_schema(args[0]), {"type": "null"}]}
    if origin is tuple:
        return {"type": "array", "items": _schema(args[0])}
    if origin is Mapping:
        return {"type": "object", "additionalProperties": _schema(args[1])}
    if t is object:
        return {}
    if issubclass(t, Enum):
        return {"type": "string", "enum": [e.value for e in t]}
    if issubclass(t, Message):
        return dict(t.schema())
    return {
        "type": {int: "integer", str: "string", bool: "boolean", float: "number"}[t]
    }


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
        for name, t in _types(type(self)).items():
            try:
                object.__setattr__(self, name, _decode(t, getattr(self, name)))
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
        return canonical_json(self.to_dict())

    @classmethod
    def from_json(cls: type[T], raw: bytes | str) -> T:
        data = raw.encode() if isinstance(raw, str) else raw
        cls._check_size(data)
        return cls.from_dict(
            json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
        )

    @classmethod
    def from_dict(cls: type[T], data: Mapping[str, object]) -> T:
        if not isinstance(data, Mapping) or set(data) - _types(cls).keys():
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
            "properties": {k: _schema(t) for k, t in _types(cls).items()},
            "required": [
                f.name
                for f in fields(cls)
                if f.default is MISSING and f.default_factory is MISSING
            ],
        }
        if cls.max_bytes is not None:
            result["x-maxBytes"] = cls.max_bytes
        return result
