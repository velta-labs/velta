"""Compatibility imports for scratch layout and NumPy simulation."""

from ._cpu import run_arena as run
from ._plan import layout, verify

__all__ = ["layout", "verify", "run"]
