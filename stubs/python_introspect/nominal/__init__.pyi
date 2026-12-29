"""What arraybridge uses of python_introspect.nominal."""

from abc import ABC
from collections.abc import Callable, Mapping, Sequence
from typing import TypeAlias, TypeVar, overload

JsonScalarValue: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalarValue | Sequence["JsonValue"] | Mapping[str, "JsonValue"]

_T = TypeVar("_T")
_V = TypeVar("_V")

class DeclaredRecord(ABC): ...
class MalformedRecord(ValueError): ...  # noqa: N818

class NullPresence:
    @classmethod
    def holds_value(cls, value: object) -> bool: ...
    @classmethod
    def map_value(cls, value: _T | None, transform: Callable[[_T], _V]) -> _V | None: ...

class FieldCodec:
    @staticmethod
    def parse(raw: bytes | str) -> JsonValue: ...
    @staticmethod
    def compact(
        value: object,
        *,
        ensure_ascii: bool = ...,
        sort_keys: bool = ...,
        allow_nan: bool = ...,
    ) -> str: ...
    @classmethod
    def encode(cls, value: object, annotation: object = ...) -> JsonValue: ...
    @classmethod
    def encode_record(cls, value: object) -> dict[str, JsonValue]: ...
    @classmethod
    def record_schema(cls, target: object) -> dict[str, JsonValue]: ...
    @classmethod
    def require_fields(cls, record: object, *names: str) -> None: ...
    @overload
    @classmethod
    def decode(cls, target: type[_T], data: object) -> _T: ...
    @overload
    @classmethod
    def decode(cls, target: object, data: object) -> object: ...
