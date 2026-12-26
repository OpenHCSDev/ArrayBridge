from __future__ import annotations

import numpy as np
import pytest

from arraybridge import ArrayGeometry, ArrayPayload


class DeviceArray:
    """Array-shaped value that rejects implicit host conversion."""

    shape = (2, 3, 4)

    def __array__(self, dtype=None):
        del dtype
        raise TypeError("implicit host conversion is forbidden")


class DevicePayload(ArrayPayload):
    def __init__(self, data):
        self.data = data

    def array_payload_data(self):
        return self.data

    def with_data(self, data):
        return type(self)(data)


def test_array_geometry_reads_declared_device_shape_without_host_conversion() -> None:
    assert ArrayGeometry.from_value(DeviceArray()) == ArrayGeometry((2, 3, 4))


def test_array_geometry_unwraps_nominal_array_payload() -> None:
    assert ArrayGeometry.from_value(DevicePayload(DeviceArray())) == ArrayGeometry((2, 3, 4))


def test_array_geometry_falls_back_for_python_array_inputs() -> None:
    assert ArrayGeometry.from_value([[1, 2], [3, 4]]) == ArrayGeometry((2, 2))
    assert ArrayGeometry.from_value(np.zeros((4, 5))) == ArrayGeometry((4, 5))


def test_array_geometry_requires_concrete_shape() -> None:
    class UnshapedValue:
        def __array__(self, dtype=None):
            del dtype
            raise TypeError("not an array")

    with pytest.raises(TypeError, match="Runtime output requires concrete array geometry"):
        ArrayGeometry.require_from_value(
            UnshapedValue(),
            value_name="Runtime output",
        )


class DegenerateDeviceArray:
    """Device array whose shape property fails (e.g. pyclesperanto pointlist_to_labelled_spots)."""

    __module__ = "pyclesperanto._tier0"

    @property
    def shape(self) -> tuple[int, ...]:
        raise ValueError("Invalid dimension value")


def test_array_geometry_rejects_degenerate_device_shape_and_non_array_descriptors() -> None:
    from arraybridge.libraries import ArrayLibrary

    degenerate = DegenerateDeviceArray()
    assert ArrayGeometry.from_value(degenerate) is None
    assert ArrayGeometry.from_value(DevicePayload(degenerate)) is None
    assert ArrayGeometry.from_value(np.dtype(np.float32)) is None
    assert ArrayGeometry.from_value(object()) is None
    assert ArrayGeometry.from_value("text") is None
    assert ArrayGeometry.from_declared([[1, 2], [3, 4]]) is None
    assert ArrayLibrary.named("pyclesperanto").accepts("text") is False
    assert ArrayLibrary.named("pyclesperanto").accepts([[1, 2], [3, 4]]) is False
    assert ArrayLibrary.named("pyclesperanto").accepts(degenerate) is False
    assert ArrayLibrary.named("pyclesperanto").accepts(DeviceArray()) is True

    with pytest.raises(ValueError, match="non-negative"):
        ArrayGeometry((-1, 4))
    with pytest.raises(TypeError, match="Boolean"):
        ArrayGeometry((True, 4))
