# SPDX-License-Identifier: Apache-2.0
"""Build a private SageAttention3 SM120 extension with log-sum-exp output for MAGI-2."""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from torch.utils.cpp_extension import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="SageAttention source tree's sageattention3_blackwell directory, including csrc/cutlass")
    parser.add_argument("output", type=Path, help="Directory on PYTHONPATH")
    args = parser.parse_args()
    source = args.source.resolve()
    cutlass = source / "csrc/cutlass"
    with tempfile.TemporaryDirectory() as work:
        kernel = Path(work) / "blackwell"
        shutil.copytree(source / "sageattn3/blackwell", kernel)
        patch = Path(__file__).with_name("sage3_lse.patch").resolve()
        subprocess.run(["patch", "-p0", "-i", str(patch)], cwd=kernel, check=True)
        ext = load(
            name="sageattn3_lse_cuda",
            sources=[str(kernel / "api.cu")],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++17",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "--use_fast_math",
                "-DCUTLASS_DEBUG_TRACE_LEVEL=0",
                "-DNDEBUG",
                "-DQBLKSIZE=128",
                "-DKBLKSIZE=128",
                "-DCTA256",
                "-DDQINRMEM",
                "-DEXECMODE=0",
                "-gencode",
                "arch=compute_120a,code=sm_120a",
                "--threads=4",
            ],
            extra_include_paths=[str(source / "sageattn3"), str(cutlass / "include"), str(cutlass / "tools/util/include")],
            extra_ldflags=["-lcuda"],
            build_directory=work,
        )
        args.output.mkdir(exist_ok=True, parents=True)
        print(shutil.copy2(ext.__file__, args.output))


if __name__ == "__main__":
    main()
