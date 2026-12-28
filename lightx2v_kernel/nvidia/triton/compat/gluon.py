# SPDX-License-Identifier: Apache-2.0
"""Hopper TMA bindings shared by SageAttention 2 and MAGI-2 MoE."""

import triton
from triton.experimental.gluon.language.nvidia.hopper import tma

# Source checkouts and --no-deps installs can bypass the package minimum.
# Earlier Gluon releases use a different warp_specialize calling convention.
if tuple(map(int, triton.__version__.split(".")[:2])) < (3, 6):
    raise ImportError("Hopper Gluon kernels require Triton >= 3.6")

# Triton 3.8 introduced these names. In 3.9 the old symbols still exist
# but raise when called. Bind the actual Gluon builtins before JIT tracing.
if hasattr(tma, "async_load"):
    tma_load = tma.async_load
    tma_store = tma.async_store
else:
    tma_load = tma.async_copy_global_to_shared
    tma_store = tma.async_copy_shared_to_global
