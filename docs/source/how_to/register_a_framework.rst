Register a Custom Array Library or Wire Frame
=============================================

ArrayBridge derives ``MemoryType`` enum members, ``@<library>`` decorators, and
``ConversionRoute`` selection directly from ``ArrayLibrary`` subclasses.

Declare a Custom ``ArrayLibrary`` Subclass
------------------------------------------

Subclass ``ArrayLibrary`` (plus shared capability bases such as ``HostDevices``
or ``AcceleratorDevices``) and declare ``name``. Registration updates
``ArrayLibrary.__registry__``, ``MemoryType``, and ``arraybridge.<name>``
without editing central tables:

.. code-block:: python

   import numpy as np
   from arraybridge import HOST, ArrayGeometry, ArrayPayload
   from arraybridge.wire_frame import ArrayAxisSlice, ArrayRoiSelection

   geometry = ArrayGeometry.require_from_value(np.zeros((4, 8, 16), dtype=np.uint16))
   assert geometry.shape == (4, 8, 16)
   assert geometry.ndim == 3

   roi = ArrayRoiSelection.from_slices((slice(0, 2), slice(None), slice(0, 16, 2)))
   assert roi.axes[0] == ArrayAxisSlice(start=0, stop=2, step=1)
   assert roi.axes[2].projected_extent(16) == 8

Wrap Custom Array Containers with ``ArrayPayload``
--------------------------------------------------

When domain metadata travels alongside an array buffer, inherit from
``ArrayPayload`` and implement ``array_payload_data()`` and ``with_data(data)``.
Library decorators and ``ArrayGeometry`` unwrap and rewrap the payload without
discarding its domain context. See ``ADDING_NEW_FRAMEWORKS.md`` for the full
role-inheritance checklist.
