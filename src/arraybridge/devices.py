"""Where an array's bytes live, independent of any array library."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, TypeVar

if TYPE_CHECKING:
    import numpy as np

NativeT = TypeVar("NativeT")
ContraNativeT = TypeVar("ContraNativeT", contravariant=True)
R = TypeVar("R")


class DeviceLibraryOwner(Protocol[NativeT]):
    """Nominal library operations dispatched by a Device value."""

    def device_scope(self, device: Device) -> AbstractContextManager[object]: ...
    def _host_scope_for(self, device: HostDevice) -> AbstractContextManager[object]: ...
    def _activate_host_for(self, device: HostDevice) -> None: ...
    def _move_to_host_for(self, data: NativeT, device: HostDevice) -> NativeT: ...
    def _place_on_host_for(self, data: np.ndarray, device: HostDevice) -> NativeT: ...
    def _accelerator_scope_for(
        self, device: AcceleratorDevice
    ) -> AbstractContextManager[object]: ...
    def _activate_accelerator_for(self, device: AcceleratorDevice) -> None: ...
    def _move_to_accelerator_for(self, data: NativeT, device: AcceleratorDevice) -> NativeT: ...
    def _place_on_accelerator_for(self, data: np.ndarray, device: AcceleratorDevice) -> NativeT: ...
    def _unsupported_scope_for(self, device: Device) -> AbstractContextManager[object]: ...
    def _unsupported_activate_for(self, device: Device) -> None: ...
    def _unsupported_move_for(self, data: NativeT, device: Device) -> NativeT: ...
    def _unsupported_place_for(self, data: np.ndarray, device: Device) -> NativeT: ...


class HostBufferOwner(Protocol[ContraNativeT]):
    """Library operations required to inspect main-memory buffer addresses."""

    def nbytes_of(self, data: ContraNativeT) -> int: ...
    def _first_element_address(self, data: ContraNativeT) -> int: ...


class AcceleratorCallOwner(Protocol):
    """Library operation executing a call inside an accelerator device scope."""

    def _execute_on_accelerator(
        self,
        device: AcceleratorDevice | None,
        call: Callable[[], R],
        *,
        oom_recovery: bool,
    ) -> R: ...


class Device(ABC):
    """One place an array library can hold an array."""

    @property
    @abstractmethod
    def label(self) -> str:
        """Short text naming this device in records and messages."""

    def handle_array_scope(
        self, owner: DeviceLibraryOwner[NativeT]
    ) -> AbstractContextManager[object]:
        """Return the active device scope when this device is an accelerator."""
        del owner
        return nullcontext()

    def scope_on(self, owner: DeviceLibraryOwner[NativeT]) -> AbstractContextManager[object]:
        """Enter this device's creation scope on ``owner``."""
        return owner._unsupported_scope_for(self)

    def activate_on(self, owner: DeviceLibraryOwner[NativeT]) -> None:
        """Select this device as the current device on ``owner``."""
        owner._unsupported_activate_for(self)

    def move_on(self, owner: DeviceLibraryOwner[NativeT], data: NativeT) -> NativeT:
        """Move ``data`` onto this device on ``owner``."""
        return owner._unsupported_move_for(data, self)

    def place_on(self, owner: DeviceLibraryOwner[NativeT], data: np.ndarray) -> NativeT:
        """Place a host NumPy array onto this device on ``owner``."""
        return owner._unsupported_place_for(data, self)

    def run_accelerator_call(
        self,
        owner: AcceleratorCallOwner,
        call: Callable[[], R],
        *,
        oom_recovery: bool,
    ) -> R:
        """Run ``call`` on this accelerator, or directly when not an accelerator."""
        del owner, oom_recovery
        return call()

    def handle_exports_dlpack_from(self) -> bool:
        """Return whether accelerator-only DLPack exporters can export from this device."""
        return False

    def handle_host_address_of(self, data: NativeT, owner: HostBufferOwner[NativeT]) -> int | None:
        """Return the host buffer address when this device is main memory."""
        del data, owner
        return None

    def handle_imports_dlpack_from(self) -> bool:
        """Return whether accelerator-only DLPack importers can wrap a buffer on this device."""
        return True

    def handle_shares_numpy_buffer_on(self) -> bool:
        """Return whether NumPy buffer sharing applies on this device."""
        return False


@dataclass(frozen=True, slots=True)
class HostDevice(Device):
    """Main memory."""

    @property
    def label(self) -> str:
        return "host"

    def scope_on(self, owner: DeviceLibraryOwner[NativeT]) -> AbstractContextManager[object]:
        return owner._host_scope_for(self)

    def activate_on(self, owner: DeviceLibraryOwner[NativeT]) -> None:
        owner._activate_host_for(self)

    def move_on(self, owner: DeviceLibraryOwner[NativeT], data: NativeT) -> NativeT:
        return owner._move_to_host_for(data, self)

    def place_on(self, owner: DeviceLibraryOwner[NativeT], data: np.ndarray) -> NativeT:
        return owner._place_on_host_for(data, self)

    def handle_host_address_of(self, data: NativeT, owner: HostBufferOwner[NativeT]) -> int | None:
        if owner.nbytes_of(data) == 0:
            return None
        return owner._first_element_address(data)

    def handle_imports_dlpack_from(self) -> bool:
        return False

    def handle_shares_numpy_buffer_on(self) -> bool:
        return True


@dataclass(frozen=True, slots=True)
class AcceleratorDevice(Device):
    """One accelerator, numbered as its library numbers its accelerators."""

    index: int

    @property
    def label(self) -> str:
        return f"accelerator:{self.index}"

    def handle_array_scope(
        self, owner: DeviceLibraryOwner[NativeT]
    ) -> AbstractContextManager[object]:
        return owner.device_scope(self)

    def scope_on(self, owner: DeviceLibraryOwner[NativeT]) -> AbstractContextManager[object]:
        return owner._accelerator_scope_for(self)

    def activate_on(self, owner: DeviceLibraryOwner[NativeT]) -> None:
        owner._activate_accelerator_for(self)

    def move_on(self, owner: DeviceLibraryOwner[NativeT], data: NativeT) -> NativeT:
        return owner._move_to_accelerator_for(data, self)

    def place_on(self, owner: DeviceLibraryOwner[NativeT], data: np.ndarray) -> NativeT:
        return owner._place_on_accelerator_for(data, self)

    def run_accelerator_call(
        self,
        owner: AcceleratorCallOwner,
        call: Callable[[], R],
        *,
        oom_recovery: bool,
    ) -> R:
        return owner._execute_on_accelerator(self, call, oom_recovery=oom_recovery)

    def handle_exports_dlpack_from(self) -> bool:
        return True


@dataclass(frozen=True, slots=True)
class NamedDevice(Device):
    """A device a library identifies by name rather than as a numbered accelerator."""

    name: str

    @property
    def label(self) -> str:
        return f"device:{self.name}"


HOST = HostDevice()
