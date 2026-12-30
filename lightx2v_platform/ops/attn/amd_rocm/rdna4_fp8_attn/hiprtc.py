"""Compile and launch HIP kernels with the libraries that ROCm PyTorch has already loaded. No hipcc is needed."""

import ctypes
from functools import cache

import torch


@cache
def _library(name):
    with open("/proc/self/maps") as maps:
        path = next((line.split()[-1] for line in maps if f"/{name}.so" in line), f"{name}.so")
    return ctypes.CDLL(path)


def _argument(value):
    if value is None or isinstance(value, torch.Tensor):
        return ctypes.c_void_p(None if value is None else value.data_ptr())
    return ctypes.c_int(value) if isinstance(value, int) else value


class Program:
    """Kernels of one HIP source on the current device."""

    def __init__(self, source, kernels):
        rtc, self._hip = _library("libhiprtc"), _library("libamdhip64")
        arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
        program, size, module = ctypes.c_void_p(), ctypes.c_size_t(), ctypes.c_void_p()
        rtc.hiprtcCreateProgram(ctypes.byref(program), source.encode(), b"kernel.hip", 0, None, None)
        for name in kernels:
            rtc.hiprtcAddNameExpression(program, name.encode())
        options = (ctypes.c_char_p * 3)(f"--offload-arch={arch}".encode(), b"-O3", b"-std=c++17")
        failed = rtc.hiprtcCompileProgram(program, len(options), options)
        if failed:
            rtc.hiprtcGetProgramLogSize(program, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value + 1)
            rtc.hiprtcGetProgramLog(program, log)
            raise RuntimeError(f"HIP kernels do not compile for {arch} (error {failed}):\n{log.value.decode(errors='replace')[-4000:]}")
        rtc.hiprtcGetCodeSize(program, ctypes.byref(size))
        code = ctypes.create_string_buffer(size.value)
        rtc.hiprtcGetCode(program, code)
        self._check(self._hip.hipModuleLoadData(ctypes.byref(module), code))
        self._functions = {}
        for name in kernels:
            lowered, function = ctypes.c_char_p(), ctypes.c_void_p()
            rtc.hiprtcGetLoweredName(program, name.encode(), ctypes.byref(lowered))
            self._check(self._hip.hipModuleGetFunction(ctypes.byref(function), module, lowered))
            self._functions[name] = function
        rtc.hiprtcDestroyProgram(ctypes.byref(program))

    @staticmethod
    def _check(error):
        if error:
            raise RuntimeError(f"HIP error {error}")

    def launch(self, name, grid, *args):
        """Queue `grid` workgroups of 256 threads on the current stream. args: tensors, integers or a ctypes structure."""
        args = [_argument(a) for a in args]
        pointers = (ctypes.c_void_p * len(args))(*(ctypes.addressof(a) for a in args))
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self._check(self._hip.hipModuleLaunchKernel(self._functions[name], *grid, 1, 256, 1, 1, 0, stream, pointers, None))
