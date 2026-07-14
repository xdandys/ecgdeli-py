"""Port of ``ECG_Processing/l_operator.m``."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def l_operator(x: ArrayLike, y: ArrayLike, centering: str | None = None) -> float:
    """``l_operator.m:44``: a normalised similarity measure between two signals.

    ``lop = (2 x'y) / (x'x + y'y)`` -- 1 for identical signals, -1 for negated ones, 0 for
    orthogonal. Unlike a correlation coefficient it is *not* scale-invariant: ``l_operator(
    x, 2x)`` is 0.8, not 1. That is the point of it, and it is why the ``'centered'`` option
    exists.

    ``:87`` special-cases two all-zero signals to ``1`` rather than ``0/0``. A dead lead
    compared against another dead lead is "identical", not undefined.

    Args:
        x: first signal. A row vector is silently transposed (``:66``); a matrix errors.
        y: second signal, same length.
        centering: ``None`` or ``'non_centered'`` (default) to compare as-is;
            ``'centered'`` to subtract each signal's mean first. Anything else errors.

    Only one function calls this -- ``Create_Template.m:180``, with two column vectors and
    no option -- so the ``'centered'`` branch is **untested by any caller in the toolbox**.
    It is ported and golden-tested here regardless, because "nothing calls it" is not the
    same as "nothing will".
    """
    # `:47-57`. MATLAB accepts the flag only as these two exact strings.
    if centering is None or centering == "non_centered":
        do_center = False
    elif centering == "centered":
        do_center = True
    else:
        raise ValueError(
            "Wrong optional input. The optional input to use HRT rules must be either "
            "'centered' or 'non_centered'"
        )

    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)

    # `:60`. MATLAB compares length(), which is the LONGEST dimension -- so a 1x5 and a 5x1
    # pass this check and are then both transposed to columns. Checking .size reproduces
    # that for the vector inputs the next guard admits.
    if xs.size != ys.size:
        raise ValueError("Signals must have the same length")

    # `:65-78`. `isvector([])` is false in MATLAB, so an empty input fails here, not at the
    # length check -- and it fails naming x even when both are empty.
    for name, v in (("x", xs), ("y", ys)):
        if v.ndim > 2 or (v.ndim == 2 and min(v.shape) != 1) or v.size == 0:
            raise ValueError(f"Signal {name} must be a standing vector")

    xv = xs.reshape(-1)
    yv = ys.reshape(-1)

    if do_center:
        xv = xv - np.mean(xv)
        yv = yv - np.mean(yv)

    # `:87`. Note this runs AFTER centering, so two identical constant signals -- which
    # centre to all-zero -- also return 1.
    if bool(np.all(xv == 0)) and bool(np.all(yv == 0)):
        return 1.0

    return float(2 * (xv @ yv) / (xv @ xv + yv @ yv))
