"""Build the released SF3D CPU extensions without MetaX cu-bridge."""

import os
import runpy
import sys

# Import first: MetaX torch changes CXX during initialization.
import torch.utils.cpp_extension  # noqa: F401

os.environ.update(CC="gcc", CXX="g++", USE_CUDA="0", USE_METAL="0")
os.environ.setdefault("MAX_JOBS", "2")
sys.argv = ["setup.py", "bdist_wheel"]
runpy.run_path("setup.py", run_name="__main__")
