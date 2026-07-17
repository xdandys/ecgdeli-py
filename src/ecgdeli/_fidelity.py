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


# --------------------------------------------------------------------------------------
# The Fixes registry: the switchable output-affecting defects.
#
# One registry replaces the per-module ``_bNN_*()`` helpers and the scattered inline
# ``strict_matlab()`` branches. ``_FIXES`` IS the documented fidelity surface -- every
# switchable defect appears here exactly once, and nothing else in the tree branches on
# fidelity. Call-sites read ``fix_active(id)`` ("is this fix applied?"); the two-arm value
# logic stays at the call-site (B15's fixed value is a runtime column, not a constant).
# --------------------------------------------------------------------------------------

#: id -> one line naming what the fix does. Ordered by id. B9 has two call-sites
#: (``T_Detection`` + ``Check_T_Wave``) but one row. B4 and B5 are a SINGLE coupled defect
#: split across two ids: ``only_fix("B4")`` alone builds ``QRS_region`` from an un-trimmed
#: ``R_Synced``, a state MATLAB never produced -- never activate one without the other.
_FIXES: dict[str, str] = {
    "B3": "Sync_R_Peaks: return empty on an empty vote instead of crashing",
    "B4": "QRS_Detection: build QRS_region AFTER the head/tail trims (coupled with B5)",
    "B5": "QRS_Detection: overrun test on R_Synced[-1], keeping the head (coupled with B4)",
    "B6": "Check_Small_RR: the intended roughness comparison -- drop the artefact, not the beat",
    "B7": "QRS_Detection: route a sub-4 s signal into the single-block branch, not a crash",
    "B7b": "Remove_QRS_single: borrow branch 3's bounds guard on the left-clip write",
    "B9": "T_Detection/Check_T_Wave: index MP/SP/TPOS by Ind_QRS_normal(i), not the counter",
    "B11": "T_Detection: the -1 that ~30 window->absolute conversions miss (0 matlab, 1 fixed)",
    "B15": "T_Detection: the T-onset lookup column, lvl where MATLAB hardcodes 5",
    "B16": "P_Detection: the overrun clamp targets column 7 (P offset), not column 6 (P onset)",
    "B22": "Create_Template: de-mean Template_matrix by its own per-column mean",
    "B23": "T_Detection: test length(Ind_QRS_normal) AFTER the emptying trim, not before",
    "B25": "ExtractIntervalFeatures: the true 1000/fs samples->ms factor, not the hardcoded 2.*",
    "B26": "QRS_Detection: 20 ms QRS on/off donoff (the sibling's value), not 25 ms",
    "B27": "Get_P_Morphology: redesign the low-pass FIR at the true rate, not the 1000 Hz taps",
    "B30": "Sync_Beats: delete only the beats that cleared the vote, not every matched beat",
    "B45": "P_Detection: reconcile the cumsum vs find-over-diff index spaces in snapping",
    "B46": "P_Detection: search_p's left-clip returns the window's own index (wrong value + crash)",
    "B47": "P_Detection: clip guards test < 1 (1-based); empty-template guards get their fallback",
}

#: Per-bug activation overrides, set only by :func:`only_fix`. An id present here wins over the
#: global mode; absent ids fall through to it. Empty in normal operation.
_OVERRIDES: dict[str, bool] = {}


def fix_active(bug: str) -> bool:
    """True when *bug*'s fix is applied.

    Defaults to the global mode: every fix is active under ``set_fidelity("fixed")`` and inactive
    under ``"matlab"`` (F1 -- the default stays bug-for-bug). :func:`only_fix` can override a
    single bug independent of the mode, and that override wins.

    Raises:
        KeyError: if ``bug`` is not a switchable fix (see :data:`_FIXES`).
    """
    if bug not in _FIXES:
        raise KeyError(f"{bug!r} is not a switchable fix; see ecgdeli._fidelity._FIXES")
    if bug in _OVERRIDES:
        return _OVERRIDES[bug]
    return not strict_matlab()


@contextmanager
def only_fix(bug: str, active: bool = True) -> Iterator[None]:
    """Apply (``active=True``) or withhold (``active=False``) exactly ONE fix, independent of the
    global mode and of every other bug -- the per-bug measurement primitive.

    Flipping the whole mode confounds a per-bug measurement: B11's ``-1`` moves ``isoPosition`` on
    every lead, so a single-bug test run through ``fidelity("fixed")`` reports the wrong cause when
    something else on the path also moved. ``only_fix`` pins one id and leaves all others at the
    global default.

    Raises:
        KeyError: if ``bug`` is not a switchable fix (see :data:`_FIXES`).
    """
    if bug not in _FIXES:
        raise KeyError(f"{bug!r} is not a switchable fix; see ecgdeli._fidelity._FIXES")
    had_prev = bug in _OVERRIDES
    prev = _OVERRIDES.get(bug, False)
    _OVERRIDES[bug] = active
    try:
        yield
    finally:
        if had_prev:
            _OVERRIDES[bug] = prev
        else:
            _OVERRIDES.pop(bug, None)
