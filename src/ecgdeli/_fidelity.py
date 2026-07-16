"""The fidelity mode switch.

ECGdeli's MATLAB source carries ~28 real defects. This port replicates them
bit-for-bit by default, which gives every stage an objective pass/fail gate
against a MATLAB golden. Fixes are opt-in and never applied silently.

    ecgdeli.set_fidelity("matlab")   # default: bugs replicated
    ecgdeli.set_fidelity("fixed")    # opt-in: documented fixes applied
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

Fidelity = Literal["matlab", "fixed"]

_fidelity: Fidelity = "matlab"


def set_fidelity(mode: Fidelity) -> None:
    """Select the global fidelity mode.

    Raises:
        ValueError: if ``mode`` is not ``"matlab"`` or ``"fixed"``.
    """
    global _fidelity
    if mode not in ("matlab", "fixed"):
        raise ValueError(f"fidelity must be 'matlab' or 'fixed', got {mode!r}")
    _fidelity = mode


def get_fidelity() -> Fidelity:
    """Return the active fidelity mode."""
    return _fidelity


def strict_matlab() -> bool:
    """True when replicated-bug behaviour is in force."""
    return _fidelity == "matlab"


@contextmanager
def fidelity(mode: Fidelity) -> Iterator[None]:
    """Temporarily select a fidelity mode, restoring the previous one on exit."""
    previous = get_fidelity()
    set_fidelity(mode)
    try:
        yield
    finally:
        set_fidelity(previous)
