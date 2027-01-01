Conversion Routes, Device Identity, and Zero-Import Discovery
=============================================================

ArrayBridge separates where bytes live (``Device``) from which library owns the
handle (``ArrayLibrary``) so callers never trigger silent device fallback or
eager GPU driver initialization.

Ordered Five-Mechanism Route Lattice
------------------------------------

``ConversionRoute`` evaluates candidate mechanisms in strict priority order:

1. ``StaysInPlace`` (``"stays in place"``): identical library and target device.
2. ``DeviceMove`` (``"device move"``): same library moving between two devices.
3. ``DLPackExchange`` (``"dlpack"``): zero-copy buffer handoff across libraries on a shared device.
4. ``SharedHostBuffer`` (``"shared host buffer"``, under ``HostExchange``): zero-copy main-memory view through NumPy buffer sharing.
5. ``HostCopy`` (``"host copy"``, under ``HostExchange``): explicit host staging through NumPy.

``ConversionRoute.planned(source_lib, source_device, target_lib, target_device)``
reads only class declarations and ``Device`` values, so pipelines can inspect
transfer costs at compile time without importing PyTorch, CuPy, JAX, TensorFlow,
or pyclesperanto.

Per-Library Device Numbering and Stream Isolation
-------------------------------------------------

``HOST`` represents main memory, ``AcceleratorDevice(index)`` represents an
accelerator numbered in a specific library's device list, and
``NamedDevice(name)`` represents non-indexed OpenCL or custom devices. For CUDA
libraries (``CudaLibrary``), decorated calls enter a thread-local stream on the
device holding the call's array arguments without touching CUDA during
host-only execution.
