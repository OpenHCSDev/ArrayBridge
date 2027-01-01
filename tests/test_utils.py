"""Tests for arraybridge.utils module."""

import numpy as np
import pytest

from arraybridge.utils import _ensure_module, _supports_dlpack
from tests.fakes import FakeTensorflow, installed_driver_module


class TestEnsureModule:
    """Tests for _ensure_module function."""

    def test_ensure_existing_module(self):
        np_module = _ensure_module("numpy")
        assert np_module is not None
        assert np_module.array is np.array

    def test_ensure_nonexistent_module_raises(self):
        with pytest.raises(ImportError) as exc_info:
            _ensure_module("nonexistent_module_xyz")
        assert "required" in str(exc_info.value).lower()

    def test_ordinary_tensorflow_import_respects_supported_baseline(self):
        fake_tf = FakeTensorflow()
        with installed_driver_module("tensorflow", fake_tf):
            assert _ensure_module("tensorflow") is fake_tf


class TestSupportsDlpack:
    """Tests for DLPack support check helper."""

    def test_supports_dlpack_numpy(self):
        arr = np.array([1, 2, 3])
        assert _supports_dlpack(arr) is True

    def test_supports_dlpack_object_without_it(self):
        assert not _supports_dlpack({"data": [1, 2, 3]})
