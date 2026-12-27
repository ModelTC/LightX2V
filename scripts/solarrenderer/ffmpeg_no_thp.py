#!/usr/bin/env python3
"""Linux launcher for slow MP4 saves caused by transparent huge page compaction.

Set IMAGEIO_FFMPEG_EXE to this executable's absolute path to enable it.
"""

import ctypes
import os
import sys

from imageio_ffmpeg import get_ffmpeg_exe

PR_SET_THP_DISABLE = 41  # linux/prctl.h


def main():
    # Remove this wrapper from imageio's executable search before resolving the real executable.
    os.environ.pop("IMAGEIO_FFMPEG_EXE", None)
    ffmpeg = get_ffmpeg_exe()
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
    if prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    os.execvp(ffmpeg, [ffmpeg, *sys.argv[1:]])


if __name__ == "__main__":
    main()
