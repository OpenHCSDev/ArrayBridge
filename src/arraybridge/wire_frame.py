"""Network-free strided ND-array and ROI wire byte-framing.

Headers, ROI slice geometry, and compression contracts depend only on
``python_introspect.nominal`` and the Python standard library so thin UI
clients can inspect, project, and route frames without importing NumPy.
"""

from __future__ import annotations

import math
import operator
import zlib
from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, SupportsIndex

from annotated_types import Ge, Gt, MinLen, Predicate
from metaclass_registry.declared_family import DeclaredFamily
from metaclass_registry.mro_dispatch import MroDispatch, handles
from python_introspect.nominal import (
    DeclaredRecord,
    FieldCodec,
    JsonValue,
    MalformedRecord,
    NullPresence,
)

from arraybridge.array_geometry import _NUMERIC_ARRAY_KINDS, ArrayGeometry
from arraybridge.array_payload import ArrayPayload
from arraybridge.arrays import Array
from arraybridge.converters import convert_memory
from arraybridge.devices import HOST, Device
from arraybridge.libraries import ArrayLibrary
from arraybridge.types import MemoryType

if TYPE_CHECKING:
    import numpy as np


NonZeroStep = Annotated[int, Predicate(bool)]
AxisExtent = Annotated[int, Ge(0)]
PositiveByteSize = Annotated[int, Gt(0)]
NonBlankDtype = Annotated[str, MinLen(1), Predicate(str.strip)]


def _index_int(value: SupportsIndex) -> int:
    return operator.index(value)


@dataclass(frozen=True)
class ArrayAxisSlice(DeclaredRecord):
    """Nominal strided slice along one array axis."""

    start: int | None = None
    stop: int | None = None
    step: NonZeroStep = 1

    @classmethod
    def from_slice(cls, raw: slice) -> ArrayAxisSlice:
        start = _index_int(raw.start) if NullPresence.holds_value(raw.start) else None
        stop = _index_int(raw.stop) if NullPresence.holds_value(raw.stop) else None
        step = _index_int(raw.step) if NullPresence.holds_value(raw.step) else 1
        return cls(start=start, stop=stop, step=step)

    def to_slice(self) -> slice:
        return slice(self.start, self.stop, self.step)

    def projected_extent(self, axis_extent: int) -> int:
        extent = ArrayGeometry((axis_extent,)).shape[0]
        return len(range(extent)[self.to_slice()])


@dataclass(frozen=True)
class ArrayRoiSelection(DeclaredRecord):
    """Strided ND region-of-interest selection applied before wire serialization."""

    axes: tuple[ArrayAxisSlice, ...]

    @classmethod
    def from_slices(cls, slices: Sequence[slice]) -> ArrayRoiSelection:
        return cls(tuple(ArrayAxisSlice.from_slice(entry) for entry in slices))

    def to_index_tuple(self) -> tuple[slice, ...]:
        return tuple(axis.to_slice() for axis in self.axes)

    def projected_shape(self, source_shape: tuple[int, ...]) -> tuple[int, ...]:
        checked_source = ArrayGeometry(source_shape).shape
        if len(self.axes) > len(checked_source):
            raise ValueError(f"ROI rank {len(self.axes)} exceeds array rank {len(checked_source)}.")
        leading = tuple(
            axis.projected_extent(extent) for axis, extent in zip(self.axes, checked_source)
        )
        return leading + checked_source[len(self.axes) :]

    def slice_native_array(self, array: Array) -> tuple[Array, tuple[int, ...]]:
        """Slice ``array`` natively on its owning framework/device before host transfer."""
        source_shape = ArrayGeometry.require_from_value(array).shape
        expected_shape = self.projected_shape(source_shape)
        sliced_obj: object = getattr(array, "__getitem__")(self.to_index_tuple())
        ArrayLibrary.of(sliced_obj)
        if not isinstance(sliced_obj, Array):
            raise TypeError("Sliced array did not remain an admitted Array.")
        actual_shape = ArrayGeometry.require_from_value(sliced_obj).shape
        if actual_shape != expected_shape:
            raise MalformedRecord(
                f"ROI slice shape {actual_shape} disagrees with projected shape {expected_shape}."
            )
        return sliced_obj, source_shape


class _RoiApplication(MroDispatch):
    @classmethod
    def apply(
        cls,
        roi: ArrayRoiSelection | None,
        array: Array,
    ) -> tuple[Array, tuple[int, ...] | None]:
        result: list[tuple[Array, tuple[int, ...] | None]] = []
        _ROI_APPLICATION.dispatch_sync(roi, array, result)
        return result[0]

    @handles(ArrayRoiSelection)
    def selected(
        self,
        roi: ArrayRoiSelection,
        array: Array,
        result: list[tuple[Array, tuple[int, ...] | None]],
    ) -> object:
        sliced, source_shape = roi.slice_native_array(array)
        result.append((sliced, source_shape))
        return self.DISCARD

    @handles(type(None))
    def unselected(
        self,
        roi: None,
        array: Array,
        result: list[tuple[Array, tuple[int, ...] | None]],
    ) -> object:
        del roi
        result.append((array, None))
        return self.DISCARD


_ROI_APPLICATION = _RoiApplication()


class _PayloadDataIngress(MroDispatch):
    @classmethod
    def unwrap(cls, value: object) -> object:
        found: list[object] = []
        _PAYLOAD_DATA_INGRESS.dispatch_sync(value, found)
        return found[0]

    @handles(ArrayPayload)
    def from_payload(self, value: ArrayPayload, found: list[object]) -> object:
        found.append(value.array_payload_data())
        return self.DISCARD

    @handles(object)
    def raw(self, value: object, found: list[object]) -> object:
        found.append(value)
        return self.DISCARD


_PAYLOAD_DATA_INGRESS = _PayloadDataIngress()


class ArrayWireCompression(DeclaredFamily, affix="ArrayWireCompression"):
    """Nominal byte-compression family for strided ND-array wire payloads."""

    @classmethod
    @abstractmethod
    def encode_bytes(cls, raw: bytes) -> bytes:
        """Encode C-contiguous array bytes into wire payload bytes."""

    @classmethod
    @abstractmethod
    def decode_bytes(cls, payload: bytes, expected_nbytes: int) -> bytes:
        """Decode wire payload bytes and verify exact expected byte length."""


class RawArrayWireCompression(ArrayWireCompression):
    """Uncompressed C-contiguous array bytes for high-bandwidth links."""

    @classmethod
    def encode_bytes(cls, raw: bytes) -> bytes:
        return raw

    @classmethod
    def decode_bytes(cls, payload: bytes, expected_nbytes: int) -> bytes:
        if len(payload) != expected_nbytes:
            raise MalformedRecord(
                f"Raw array frame expected {expected_nbytes} bytes, received {len(payload)}."
            )
        return payload


class ZlibArrayWireCompression(ArrayWireCompression):
    """Fast bounded zlib stream compression for sparse masks, ROIs, and WAN links."""

    compression_level: int = 1

    @classmethod
    def encode_bytes(cls, raw: bytes) -> bytes:
        return zlib.compress(raw, level=cls.compression_level)

    @classmethod
    def decode_bytes(cls, payload: bytes, expected_nbytes: int) -> bytes:
        decompressor = zlib.decompressobj()
        try:
            raw = decompressor.decompress(payload, max_length=expected_nbytes + 1)
            unconsumed = decompressor.unconsumed_tail
            if not unconsumed:
                raw += decompressor.flush(max(1, expected_nbytes + 1 - len(raw)))
                unconsumed = decompressor.unconsumed_tail
        except zlib.error as error:
            raise MalformedRecord(f"Invalid zlib array frame payload: {error}") from error
        if unconsumed or len(raw) != expected_nbytes:
            raise MalformedRecord(
                f"Zlib array frame expected {expected_nbytes} bytes, decoded {len(raw)}."
            )
        return raw


@dataclass(frozen=True)
class ArrayWireHeader(DeclaredRecord):
    """NumPy-free nominal wire header describing a serialized ND array or ROI."""

    shape: tuple[AxisExtent, ...]
    dtype: NonBlankDtype
    itemsize: PositiveByteSize
    compression: type[ArrayWireCompression] = RawArrayWireCompression
    source_shape: tuple[AxisExtent, ...] | None = None
    roi: ArrayRoiSelection | None = None

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def element_count(self) -> int:
        return math.prod(self.shape)

    @property
    def expected_nbytes(self) -> int:
        return self.element_count * self.itemsize


@dataclass(frozen=True)
class ArrayWireFrame(DeclaredRecord):
    """Nominal wire frame pairing an ``ArrayWireHeader`` with binary payload bytes."""

    header: ArrayWireHeader
    payload: bytes

    @classmethod
    def from_array(
        cls,
        value: object,
        *,
        roi: ArrayRoiSelection | None = None,
        compression: type[ArrayWireCompression] = RawArrayWireCompression,
    ) -> ArrayWireFrame:
        """Slice ``value`` natively when an ROI is supplied, convert to host C-order, and frame."""
        import numpy as np

        raw_data = _PayloadDataIngress.unwrap(value)
        try:
            source_lib = ArrayLibrary.of(raw_data)
        except ValueError:
            raw_data = np.asarray(raw_data)
            source_lib = ArrayLibrary.of(raw_data)
        if not isinstance(raw_data, Array):
            raise TypeError(f"Registered library value was not admitted as Array: {raw_data!r}")

        sliced_array, source_shape = _RoiApplication.apply(roi, raw_data)
        numpy_lib = ArrayLibrary.named("numpy")
        converted = source_lib.convert_to(sliced_array, numpy_lib, HOST)
        host_array = np.ascontiguousarray(np.asarray(converted))
        if host_array.dtype.kind not in _NUMERIC_ARRAY_KINDS:
            raise TypeError("Non-numeric/object arrays cannot be serialized into wire byte frames.")

        header = ArrayWireHeader(
            shape=tuple(int(dim) for dim in host_array.shape),
            dtype=host_array.dtype.str,
            itemsize=int(host_array.dtype.itemsize),
            compression=compression,
            source_shape=source_shape,
            roi=roi,
        )
        return cls(header=header, payload=compression.encode_bytes(host_array.tobytes()))

    def to_numpy(self) -> np.ndarray:
        """Decode into a writable host NumPy ``ndarray`` matching ``header``."""
        import numpy as np

        target_dtype = np.dtype(self.header.dtype)
        if int(target_dtype.itemsize) != self.header.itemsize:
            raise MalformedRecord(
                f"Header itemsize {self.header.itemsize} disagrees with dtype {self.header.dtype} "
                f"({target_dtype.itemsize})."
            )
        raw_bytes = self.header.compression.decode_bytes(self.payload, self.header.expected_nbytes)
        return np.frombuffer(raw_bytes, dtype=target_dtype).reshape(self.header.shape).copy()

    def to_array(
        self,
        *,
        target_type: str | MemoryType = "numpy",
        device: Device = HOST,
    ) -> Array:
        """Decode and place on ``target_type`` / ``device`` via ``convert_memory``."""
        host_array = self.to_numpy()
        ArrayLibrary.of(host_array)
        if not isinstance(host_array, Array):
            raise TypeError("Host NumPy array was not admitted as Array.")
        return convert_memory(host_array, "numpy", target_type, device)

    def to_multipart(self) -> tuple[bytes, bytes]:
        """Encode as ``(compact_json_header_bytes, binary_payload_bytes)`` for ZMQ/WS."""
        header_json = FieldCodec.compact(FieldCodec.encode(self.header, ArrayWireHeader)).encode(
            "utf-8"
        )
        return (header_json, self.payload)

    @classmethod
    def from_multipart(cls, header_bytes: bytes, payload: bytes) -> ArrayWireFrame:
        """Reconstruct from multipart ``(header_bytes, payload)`` without touching NumPy."""
        header = FieldCodec.decode(ArrayWireHeader, FieldCodec.parse(header_bytes))
        return cls(header=header, payload=payload)

    def to_inline_wire(self) -> dict[str, JsonValue]:
        """Encode as a JSON object with base64 payload for JSON-only transports."""
        return FieldCodec.encode_record(self)

    @classmethod
    def from_inline_wire(cls, data: object) -> ArrayWireFrame:
        """Decode from an inline JSON wire object without touching NumPy."""
        return FieldCodec.decode(cls, data)
