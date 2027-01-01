Convert and Stack Arrays Across Memory Types
============================================

This tutorial walks through detecting an array's memory type, planning and
running an explicit conversion, and wrapping a pure array function with a
library decorator.

1. Detect and Convert Explicitly
--------------------------------

Every conversion takes the source array, ``source_type``, ``target_type``, and
an explicit target ``device`` such as ``HOST`` or ``AcceleratorDevice(0)``:

.. code-block:: python

   import numpy as np
   from arraybridge import HOST, ConversionRoute, ArrayLibrary, convert_memory, detect_memory_type

   values = np.arange(12, dtype=np.uint16).reshape(3, 4)
   assert detect_memory_type(values) == "numpy"

   numpy_lib = ArrayLibrary.named("numpy")
   route = ConversionRoute.planned(numpy_lib, HOST, numpy_lib, HOST)
   assert route.mechanism == "stays in place"

   same = convert_memory(values, source_type="numpy", target_type="numpy", device=HOST)
   assert same is values

2. Stack 2D Planes and Preserve Dtypes
--------------------------------------

``stack_slices`` and ``unstack_slices`` assemble and split 3D plane stacks on a
chosen target device, while ``@numpy`` preserves input dtypes across floating
intermediate math:

.. code-block:: python

   import numpy as np
   from arraybridge import HOST, numpy, stack_slices, unstack_slices

   @numpy
   def half_intensity(plane):
       return plane.astype(np.float32) * 0.5

   planes = [
       np.array([[0, 200], [400, 600]], dtype=np.uint16),
       np.array([[100, 300], [500, 700]], dtype=np.uint16),
   ]
   processed = [half_intensity(p) for p in planes]
   assert processed[0].dtype == np.uint16

   volume = stack_slices(processed, memory_type="numpy", device=HOST)
   assert volume.shape == (2, 2, 2)
   assert len(unstack_slices(volume, memory_type="numpy", device=HOST)) == 2
