"""Optional CUDA plugin for Velta. `velta` finds the library without importing this."""

from pathlib import Path

LIBRARY = Path(__file__).with_name("libvelta_cuda.so")
