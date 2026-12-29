"""Tests for network-free ND-array and ROI wire byte-framing."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass

import numpy as np
import pytest
from python_introspect.nominal import DeclaredRecord, FieldCodec, MalformedRecord

from arraybridge import (
    ArrayAxisSlice,
    ArrayPayload,
    ArrayRoiSelection,
    ArrayWireFrame,
    ArrayWireHeader,
    RawArrayWireCompression,
    ZlibArrayWireCompression,
)


@dataclass(frozen=True)
class _SampleImagePayload(ArrayPayload):
    channel_name: str
    pixels: np.ndarray

    def array_payload_data(self) -> np.ndarray:
        return self.pixels

    def with_data(self, data: object) -> _SampleImagePayload:
        return _SampleImagePayload(self.channel_name, np.asarray(data))


def test_thin_client_header_and_roi_never_import_numpy() -> None:
    """Thin UI clients must inspect headers, project ROIs, and route frames without NumPy."""
    code = (
        "import sys; "
        "from arraybridge.wire_frame import ("
        "ArrayAxisSlice, ArrayRoiSelection, "
        "ArrayWireFrame, ArrayWireHeader, ZlibArrayWireCompression"
        "); "
        "roi = ArrayRoiSelection([ArrayAxisSlice(1, 5, 2), ArrayAxisSlice(0, 8, 4)]); "
        "assert roi.projected_shape((6, 8, 3)) == (2, 2, 3); "
        "hdr = ArrayWireHeader(shape=[2, 2, 3], dtype='<u2', itemsize=2, "
        "compression='zlib', source_shape=[6, 8, 3], roi=roi); "
        "assert hdr.shape == (2, 2, 3) and hdr.compression is ZlibArrayWireCompression; "
        "assert hdr.expected_nbytes == 24; "
        "frame = ArrayWireFrame(header=hdr, payload=b'opaque'); "
        "h_bytes, p_bytes = frame.to_multipart(); "
        "rebuilt = ArrayWireFrame.from_multipart(h_bytes, p_bytes); "
        "assert rebuilt == frame; "
        "inline_rebuilt = ArrayWireFrame.from_inline_wire(frame.to_inline_wire()); "
        "assert inline_rebuilt == frame; "
        "assert 'numpy' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


def test_raw_and_zlib_roundtrip_preserves_dtype_endianness_and_non_contiguous_views() -> None:
    source = np.arange(120, dtype=">i4").reshape(6, 4, 5)[:, ::2, 1:4]
    assert not source.flags["C_CONTIGUOUS"]

    for compression in (RawArrayWireCompression, ZlibArrayWireCompression):
        frame = ArrayWireFrame.from_array(source, compression=compression)
        assert isinstance(frame, DeclaredRecord)
        assert frame.header.shape == (6, 2, 3)
        assert frame.header.dtype == ">i4"
        assert frame.header.itemsize == 4
        assert frame.header.compression is compression

        header_bytes, payload_bytes = frame.to_multipart()
        restored = ArrayWireFrame.from_multipart(header_bytes, payload_bytes).to_numpy()
        assert restored.dtype == np.dtype(">i4")
        assert restored.flags["WRITEABLE"]
        np.testing.assert_array_equal(restored, source)

        inline_restored = ArrayWireFrame.from_inline_wire(frame.to_inline_wire()).to_numpy()
        np.testing.assert_array_equal(inline_restored, source)


def test_strided_roi_selection_and_array_payload_unwrapping() -> None:
    volume = np.zeros((16, 32, 32), dtype=np.uint16)
    volume[4, 8:16:2, 10:18:4] = np.array(
        [[101, 202], [303, 404], [505, 606], [707, 808]],
        dtype=np.uint16,
    )
    wrapped = _SampleImagePayload("DAPI", volume)
    roi = ArrayRoiSelection.from_slices(
        [slice(np.int64(4), np.int64(5)), slice(8, 16, 2), slice(10, 18, 4)]
    )

    frame = ArrayWireFrame.from_array(wrapped, roi=roi, compression=ZlibArrayWireCompression)
    assert frame.header.source_shape == (16, 32, 32)
    assert frame.header.shape == (1, 4, 2)
    assert frame.header.expected_nbytes == 16
    assert len(frame.payload) < volume.nbytes

    decoded = frame.to_array(target_type="numpy")
    np.testing.assert_array_equal(decoded, volume[4:5, 8:16:2, 10:18:4])


def test_declared_record_constraints_and_corrupted_frames_fail_closed() -> None:
    seq_roi = ArrayRoiSelection.from_slices([slice(1, 2)])
    seq_frame = ArrayWireFrame.from_array([[1.5, 2.5], [3.5, 4.5]], roi=seq_roi)
    np.testing.assert_array_equal(seq_frame.to_numpy(), np.array([[3.5, 4.5]]))

    with pytest.raises(ValueError, match="step"):
        ArrayAxisSlice(0, 4, 0)
    with pytest.raises(MalformedRecord):
        FieldCodec.decode(ArrayAxisSlice, {"start": 0, "stop": 4, "step": 0})

    with pytest.raises(TypeError, match="bool"):
        ArrayAxisSlice(True, 4, 1)
    with pytest.raises(MalformedRecord):
        FieldCodec.decode(ArrayAxisSlice, {"start": True, "stop": 4, "step": 1})

    with pytest.raises(ValueError, match="shape"):
        ArrayWireHeader(shape=(-1, 4), dtype="<f4", itemsize=4)
    with pytest.raises(ValueError, match="dtype"):
        ArrayWireHeader(shape=(2, 2), dtype="   ", itemsize=4)
    with pytest.raises(ValueError, match="itemsize"):
        ArrayWireHeader(shape=(2, 2), dtype="<f4", itemsize=0)
    with pytest.raises(TypeError, match="Non-numeric/object"):
        ArrayWireFrame.from_array(np.array([object(), object()], dtype=object))

    arr = np.ones((4, 4), dtype=np.float32)
    raw_frame = ArrayWireFrame.from_array(arr, compression=RawArrayWireCompression)
    truncated = ArrayWireFrame(header=raw_frame.header, payload=raw_frame.payload[:-3])
    with pytest.raises(MalformedRecord, match="expected 64 bytes"):
        truncated.to_numpy()

    oversized_zlib = ArrayWireFrame(
        header=ArrayWireHeader(
            shape=(2, 2), dtype="<u1", itemsize=1, compression=ZlibArrayWireCompression
        ),
        payload=ZlibArrayWireCompression.encode_bytes(b"0123456789"),
    )
    with pytest.raises(MalformedRecord, match="expected 4 bytes"):
        oversized_zlib.to_numpy()

    encoded_frame = FieldCodec.encode(raw_frame, ArrayWireFrame)
    assert FieldCodec.decode(ArrayWireFrame, encoded_frame) == raw_frame
    schema = FieldCodec.record_schema(ArrayWireFrame)
    assert schema["type"] == "object"
