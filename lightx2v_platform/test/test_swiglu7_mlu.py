# SPDX-License-Identifier: Apache-2.0
"""Contract and parity checks for Cambricon MLU swiglu7. Run with PLATFORM=cambricon_mlu."""

import pytest
import torch


def _swiglu7_ref(x):
    gate, up = x.float().chunk(2, dim=-1)
    gate = gate.clamp(max=7.0)
    up = up.clamp(min=-7.0, max=7.0)
    return (gate * torch.sigmoid(gate * 1.702) * (up + 1.0)).to(x.dtype)


@pytest.fixture(scope="module")
def mlu_swiglu7():
    torch_mlu = pytest.importorskip("torch_mlu")
    if not torch_mlu.mlu.is_available():
        pytest.skip("Requires Cambricon MLU hardware")
    from lightx2v_platform.ops.activation.cambricon_mlu.swiglu7 import swiglu7

    return swiglu7


@pytest.mark.parametrize("bad_shape", [(), (3,), (4, 5), (2, 3, 7)])
def test_invalid_shapes_raise_value_error(mlu_swiglu7, bad_shape):
    with pytest.raises(ValueError, match="even last dimension"):
        mlu_swiglu7(torch.zeros(bad_shape, dtype=torch.bfloat16, device="mlu"))


@pytest.mark.parametrize("empty_shape", [(0, 4096), (4, 0), (2, 0, 128)])
def test_empty_tensor(mlu_swiglu7, empty_shape):
    x = torch.empty(empty_shape, dtype=torch.bfloat16, device="mlu")
    out = mlu_swiglu7(x)
    assert tuple(out.shape) == (*empty_shape[:-1], empty_shape[-1] // 2)
    assert out.dtype == x.dtype
    assert out.device == x.device


@pytest.mark.parametrize(
    "shape,dtype,transpose_01",
    [
        ((131072, 4096), torch.bfloat16, False),
        ((7216, 32768), torch.bfloat16, False),
        ((1024, 2560), torch.bfloat16, False),  # width 1280 -> (4, 2048)
        ((17, 154), torch.bfloat16, False),  # width 77 -> (16, 128) with row and col tails
        ((17, 512), torch.bfloat16, False),  # width 256 -> (16, 256) with row tail
        ((17, 1024), torch.bfloat16, False),  # width 512 -> (16, 512) with row tail
        ((9, 2048), torch.bfloat16, False),  # width 1024 -> (8, 1024) with row tail
        ((5, 4098), torch.bfloat16, False),  # width 2049 -> 2 col tiles with row and col tails
        ((5, 8194), torch.bfloat16, False),  # width 4097 -> 3 col tiles with row and col tails
        ((4096,), torch.bfloat16, False),  # 1D input (num_rows == 1)
        ((3, 5, 256), torch.float16, True),  # 3D non-contiguous fp16
        ((32, 128), torch.float32, False),  # width 64 -> (16, 64) fp32
    ],
)
def test_mlu_numerical_parity(mlu_swiglu7, shape, dtype, transpose_01):
    torch.manual_seed(42)
    # Scale by 4.0 to exercise both gate > 7.0 and up outside [-7.0, 7.0] clamps.
    x = torch.randn(shape, dtype=dtype, device="mlu") * 4.0
    if transpose_01:
        x = x.transpose(0, 1)
    torch.testing.assert_close(mlu_swiglu7(x), _swiglu7_ref(x))


def test_int64_indexing_above_int32_elements(mlu_swiglu7):
    if hasattr(torch.mlu, "mem_get_info"):
        free_bytes, _ = torch.mlu.mem_get_info()
        if free_bytes < 8 * 1024**3:
            pytest.skip("Requires at least 8 GiB free MLU memory")
    # Row 524288 starts at input element index 2**31 (4.0 GiB BF16 input, 2.0 GiB output).
    x = torch.zeros((524289, 4096), dtype=torch.bfloat16, device="mlu")
    sample_rows = [0, 1, 524287, 524288]
    torch.manual_seed(42)
    probe = torch.randn((len(sample_rows), 4096), dtype=torch.bfloat16, device="mlu") * 4.0
    x[sample_rows] = probe
    out = mlu_swiglu7(x)
    torch.testing.assert_close(out[sample_rows], _swiglu7_ref(probe))
