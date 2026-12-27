# Cambricon MLU mesh kernels

Small-hole filling for TRELLIS.2 on Cambricon MLU devices. Includes code adapted
from [CuMesh](https://github.com/JeffreyXiang/CuMesh) under its MIT license; see
[LICENSE](LICENSE).

## Build

Use a Cambricon development environment with matching PyTorch, torch_mlu,
Neuware/CNCC and a C++ compiler. Build from this directory with the Python
interpreter used to run LightX2V:

```bash
MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps .
```

Compiled extensions depend on the vendor ABI. Rebuild the package after
changing the vendor runtime or PyTorch stack.

## Usage

```python
from lightx2v_kernel_mlu import fill_mesh_holes
vertices, faces = fill_mesh_holes(vertices, faces, max_hole_perimeter=0.03)
```

Inputs are vertices `[V,3]` and integer faces `[F,3]` on the same MLU. The result
uses FP32 vertices and int32 faces. A closed boundary loop is filled when its
perimeter is strictly smaller than `max_hole_perimeter`. Each filled loop gains
one vertex at the mean of its edge midpoints and a triangle connecting each
boundary edge to that vertex. Other vertices and faces are retained.

Invalid indices, nonfinite vertices and faces with repeated vertex IDs are
rejected.

Install this package in the LightX2V environment to enable mesh hole filling
with the [TRELLIS.2 MLU launcher](../../scripts/trellis2/README.md).
