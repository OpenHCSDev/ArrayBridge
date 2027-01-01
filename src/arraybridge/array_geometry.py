"""Framework-neutral array geometry inspection."""

from __future__ import annotations

import operator
import sys
from dataclasses import dataclass
from typing import SupportsIndex

from arraybridge.array_payload import ArrayPayload

_NUMERIC_ARRAY_KINDS = frozenset("biufcmM")
_READ_SHAPE = operator.attrgetter("shape")


def _coerce_axis_extent(axis_size: SupportsIndex) -> int:
    if isinstance(axis_size, bool):
        raise TypeError("Boolean is not a valid array axis extent.")
    extent = operator.index(axis_size)
    if extent < 0:
        raise ValueError(f"Array axis extent must be non-negative, got {extent}.")
    return extent


def _is_numpy_dtype(value: object) -> bool:
    numpy_module = sys.modules.get("numpy")
    return numpy_module is not None and isinstance(value, numpy_module.dtype)


@dataclass(frozen=True, slots=True)
class ArrayGeometry:
    """Concrete shape metadata without moving array data between frameworks."""

    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        normalized = tuple(_coerce_axis_extent(axis_size) for axis_size in self.shape)
        if normalized != self.shape:
            object.__setattr__(self, "shape", normalized)

    @property
    def ndim(self) -> int:
        """Return the rank derived from the canonical shape."""

        return len(self.shape)

    @classmethod
    def _declared_geometry(cls, data: object) -> tuple[bool, ArrayGeometry | None]:
        if _is_numpy_dtype(data):
            return True, None
        try:
            declared_shape = _READ_SHAPE(data)
        except AttributeError:
            return False, None
        except (TypeError, ValueError):
            return True, None
        if declared_shape is None:
            return False, None
        try:
            return True, cls(tuple(_coerce_axis_extent(axis_size) for axis_size in declared_shape))
        except (TypeError, ValueError):
            return True, None

    @classmethod
    def from_declared(cls, value: object) -> ArrayGeometry | None:
        """Inspect declared array shape metadata without importing libraries or converting data."""

        data = value.array_payload_data() if isinstance(value, ArrayPayload) else value
        _, geometry = cls._declared_geometry(data)
        return geometry

    @classmethod
    def from_value(cls, value: object) -> ArrayGeometry | None:
        """Inspect an array, nominal payload, or numeric sequence without moving device data."""

        data = value.array_payload_data() if isinstance(value, ArrayPayload) else value
        has_declared, geometry = cls._declared_geometry(data)
        if has_declared:
            return geometry

        import numpy as np

        try:
            array = np.asarray(data)
        except (TypeError, ValueError):
            return None
        if array.dtype.kind not in _NUMERIC_ARRAY_KINDS:
            return None
        return cls(tuple(_coerce_axis_extent(axis_size) for axis_size in array.shape))

    @classmethod
    def require_from_value(
        cls,
        value: object,
        *,
        value_name: str = "Value",
    ) -> ArrayGeometry:
        """Return concrete geometry or reject a value without an array shape."""

        geometry = cls.from_value(value)
        if geometry is None:
            raise TypeError(
                f"{value_name} requires concrete array geometry, got {type(value).__name__}."
            )
        return geometry
