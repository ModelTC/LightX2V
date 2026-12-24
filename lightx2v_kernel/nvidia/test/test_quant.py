"""Run with python test_quant.py against an SM120 LightX2V kernel build."""

import hashlib
import json

import torch
from lightx2v_kernel_nvidia import gemm


def digest(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def magnitudes(q, bits):
    # Four E3M2 values use three little-endian bytes. Ignore signed zero.
    if bits == 6:
        a, b, c = q.int().reshape(-1, 3).unbind(1)
        packed = a | (b << 8) | (c << 16)
        return torch.stack([(packed >> n) & 31 for n in (0, 6, 12, 18)], 1)
    if bits == 4:
        return torch.stack([q & 7, (q >> 4) & 7], -1)
    return q & 127


def run():
    torch.manual_seed(4301)
    errors = []
    for dtype in (torch.float16, torch.bfloat16):
        x = torch.zeros((128, 256), device="cuda", dtype=dtype)
        z = torch.zeros_like(x[0])
        gs = torch.ones((), device=x.device)
        ops = {
            "mx8": gemm.scaled_mxfp8_quant,
            "gelu8": gemm.scaled_mxfp8_gelu_quant,
            "mod8": lambda a: gemm.scaled_mxfp8_modulate_quant(a, z, z),
            "mx6": gemm.scaled_mxfp6_quant,
            "mx4": gemm.scaled_mxfp4_quant,
            "nv4": lambda a: gemm.scaled_nvfp4_quant(a, gs),
        }
        cases = {"zero": x, "near": torch.full_like(x, 2**-14), "spike": x.clone(), "normal": torch.randn_like(x)}
        cases["spike"][:, 0] = 4
        if dtype == torch.bfloat16:
            cases["min_normal"] = torch.full_like(x, 2**-126)
        for name, op in ops.items():
            bits = int(name[-1])
            for case, a in cases.items():
                q, scales = op(a)
                raw = scales.view(torch.uint8)
                mag = magnitudes(q, bits).reshape_as(a)
                block = 16 if name == "nv4" else 32
                empty = (a.reshape(-1, block) == 0).all(1)
                bad = int(mag.reshape(-1, block)[empty].count_nonzero())
                nan = int((mag == 127).sum()) if bits == 8 else 0
                ok = not (bad or nan or (raw == 255).any())
                if case == "zero" or (name == "nv4" and case in ("near", "min_normal")):
                    ok &= not bool(raw.any() or mag.any())
                elif case == "min_normal":
                    # At scale 2^-127 the input is 2 units (GELU rounds to 1).
                    expected = {4: 4, 6: 16, 8: 64}[bits] if name != "gelu8" else 56
                    ok &= not bool(raw.any()) and bool((mag == expected).all())
                else:
                    ok &= bool(mag.any() and raw.any())
                row = dict(op=name, dtype=str(dtype), case=case, q=digest(q), sf=digest(raw), zero_errors=bad, nan=nan, first=int(mag[0, 0]), scale=int(raw[0, 0]), ok=bool(ok))
                if name == "mx8" and case in ("zero", "spike"):
                    w, ws = op(torch.ones_like(x))
                    y = gemm.cutlass_scaled_mxfp8_mm(q, w, scales, ws, alpha=gs, bias=None)
                    row["gemm_nan"] = int(y.isnan().sum())
                    row["ok"] &= bool((y == (4 if case == "spike" else 0)).all())
                print(json.dumps(row))
                if not row["ok"]:
                    errors.append((name, str(dtype), case))
    return errors


if __name__ == "__main__":
    failures = run()
    if failures:
        raise AssertionError(failures)
