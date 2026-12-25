#!/usr/bin/env python3
"""Standalone environment verification script for guitar-solo-visualizer."""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys


def main() -> int:
    print("guitar-solo-visualizer standalone environment check")
    print(f"  Python   : {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
    ok = True

    if sys.version_info < (3, 10):
        print("  ERROR    : Python >= 3.10 is required.")
        ok = False

    for mod in ("PIL", "numpy", "yaml"):
        try:
            m = __import__(mod)
            print(f"  {mod:<9}: OK ({getattr(m, '__version__', 'installed')})")
        except ImportError:
            print(f"  {mod:<9}: MISSING (run: pip install -e .)")
            ok = False

    try:
        import guitarpro  # type: ignore[import-not-found]
        print(f"  gp5      : OK (PyGuitarPro {getattr(guitarpro, '__version__', 'installed')})")
    except ImportError:
        print("  gp5      : optional (install with: pip install 'guitar-solo-visualizer[gp5]')")

    for tool in ("ffmpeg", "ffprobe"):
        path = shutil.which(tool)
        if not path:
            print(f"  {tool:<9}: MISSING (install FFmpeg and ensure it is on PATH)")
            ok = False
        else:
            line = subprocess.check_output([path, "-version"], stderr=subprocess.STDOUT).decode("utf-8", errors="ignore").splitlines()[0]
            print(f"  {tool:<9}: OK ({line})")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
