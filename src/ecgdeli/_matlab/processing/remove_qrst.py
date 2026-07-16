"""Port of ``ECG_Processing/Remove_QRST.m``.

Blanks each QRS-T complex with a sigmoid ramp, leaving only the P waves behind, and returns
the fraction of the RR interval it consumed.

Load-bearing quirks: the loop stops one beat early and the tail handler (the right-clip
``elseif``) covers the final beat by extending the previous ramp to the end; and ``y1``/
``y2`` are single samples read from the ORIGINAL signal, one outside each end of the window
-- not from the partially-blanked output the way Remove_PQRS reads them.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._errors import MatlabIndexError, MatlabValueError
from ecgdeli._matlab.processing._shared import poincare_score
from ecgdeli.compat import F64, mlinspace, mmedian, mmin2, mround, mstd

#: The sigmoid is evaluated on [-6, 6]; Remove_QRS_single uses [-7, 7]. Not interchangeable.
_SIGMOID_SPAN = 6.0


def _sigmoid(count: float, dtype: np.dtype[Any]) -> F64:
    """The sigmoid ramp, built fresh inside each branch as MATLAB does.

    ``mlinspace`` because ``count`` goes negative on a non-monotone R column, where MATLAB
    yields an empty ramp rather than an error.

    PARITY(B40): Remove_QRST has no ``isa(signal,'double')`` cast, so a single signal is
    blanked in single precision. MATLAB's ``single * double`` demotes to single; NumPy
    promotes to float64, differing by one float32 ULP (~1.5e-8). Demoting ``c`` up front
    reproduces MATLAB's rule.
    """
    xc = mlinspace(-_SIGMOID_SPAN, _SIGMOID_SPAN, count)
    c: F64 = 1.0 / (1.0 + np.exp(-xc))
    return c.astype(dtype, copy=False) if dtype == np.float32 else c


def Remove_QRST(signal: ArrayLike, samplerate: float, FPT: ArrayLike) -> tuple[F64, float]:
    """Replace every QRS-T complex with a sigmoid ramp.

    Reads FPT columns 5 (Q peak) and 6 (R peak) only.

    Args:
        signal: One lead, as a column vector. Unlike its two siblings this function has no
            ``isa(signal,'double')`` cast and no ``isvector`` check (B40) -- a single signal
            is blanked in single precision, and a row vector throws.
        samplerate: In Hz.
        FPT: The N x 13 fiducial point table, 1-based.

    Returns:
        ``(sig_killed, perc)`` -- the blanked signal, and the fraction of an RR interval the
        blanking consumed. P_Detection uses ``perc`` to place P-wave search windows, so it
        is a fiducial quantity, not a diagnostic.

    Raises:
        MatlabIndexError: When FPT has fewer than 3 beats (B41).
    """
    sig_in = np.asarray(signal)

    # PARITY(B40): no `isvector` check, so a MATLAB row vector reaches the blanking loop and
    # its row subscripts ask for rows that do not exist. Guarding at entry reproduces the
    # `MATLAB:subsassigndimmismatch` throw for every input, not just one fixture's branch.
    if sig_in.ndim == 2 and sig_in.shape[0] == 1 and sig_in.size > 1:
        raise MatlabValueError(
            "MATLAB:subsassigndimmismatch",
            "Unable to perform assignment because the size of the left side is 0-by-1 "
            "and the size of the right side is 1-by-N.",
        )

    # The `single` half of B40: no cast to double, so a single signal is blanked in single
    # precision throughout.
    sig = sig_in.ravel()
    fpt = np.asarray(FPT, dtype=np.float64)
    n = sig.size

    # The template length, from the median RR. `mmin2` is MATLAB's NaN-omitting min.
    rr_med = mmedian(np.diff(fpt[:, 5]))
    L1 = float(mround(mmin2(1 / 3 * rr_med, 500 / 1000 * samplerate)))
    L2 = float(mround(mmin2(2 / 3 * rr_med, 1000 / 1000 * samplerate)))

    # The Poincare plot of consecutive RR intervals.
    RR = np.diff(fpt[:, 5])
    X: F64 = np.column_stack([RR[:-1], RR[1:]]) if RR.size >= 2 else np.zeros((RR.size, 0))

    # PARITY(B41): with fewer than 3 beats there are fewer than 2 RR intervals, `X` has no
    # second column, and MATLAB throws `MATLAB:badsubscript`. Live crash path: P_Detection
    # calls this unguarded. Replicated, no fix behind the flag.
    if X.shape[1] < 2:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            "Index in position 2 exceeds array bounds.",
        )

    # Two passes, re-centring on the survivors. `index` starts as an integer range and
    # becomes a logical mask after the first pass -- both index `X` in MATLAB.
    index: np.ndarray = np.arange(X.shape[0])
    SCORE: F64 = np.zeros((0, 2))
    Thl1 = Thl2 = np.nan
    for _ in range(2):
        SCORE = poincare_score(X, index)
        D1 = np.abs(SCORE[:, 0])
        D2 = np.abs(SCORE[:, 1])
        Thl1 = 2.5 * float(mstd(D1))
        Thl2 = 0.7 * float(mstd(D2))
        # `D1`/`D2` are the MATLAB names, not constants; SIM300 is waived for `_matlab/**`.
        index = (D1 < Thl1) & (D2 < Thl2)
        # `all([])` is TRUE in MATLAB, so an empty mask breaks out here too.
        if bool(np.all(~index)):
            break

    # `Preselected_Beats_Index` is B39 -- computed, and read only for its length.
    Preselected_Beats_Index = np.flatnonzero(index) + 1
    if Preselected_Beats_Index.size < 1 / 3 * fpt.shape[0]:
        # Two arms; note `>=` / `<=` are INCLUSIVE, which makes the ULP in `poincare_score`
        # decisive.
        if bool(np.all(~index)):
            index = (SCORE[:, 0] >= -Thl1) & (SCORE[:, 1] <= Thl2)
        else:
            index = (SCORE[:, 0] >= SCORE[index, 0].min()) & (SCORE[:, 1] <= SCORE[index, 1].max())
        # L1 is recomputed identically; only L2 moves, to the median of the SELECTED beats'
        # second RR. `median` of an empty selection is NaN, which `mmin2` discards.
        L1 = float(mround(mmin2(1 / 3 * rr_med, 500 / 1000 * samplerate)))
        sel = X[index, 1]
        sel_med = mmedian(sel)
        L2 = float(mround(mmin2(2 / 3 * sel_med, 1000 / 1000 * samplerate)))

    # `TemplateLength` and `posRpeak` are aliases; reduces to perc = (L2 - 0.05*fs)/(L1+L2+1).
    L = L1 + L2 + 1
    TemplateLength = L
    posRpeak = L1 + 1
    perc = (TemplateLength - posRpeak - 0.05 * samplerate) / TemplateLength

    # `circshift` then drop the first element == `diff(rpeak)`.
    sig_killed: F64 = np.array(sig, copy=True)
    rpeak = fpt[:, 5]
    RRint = np.diff(rpeak)

    # One beat short of the end -- see the module docstring.
    for i in range(fpt.shape[0] - 1):
        R = int(rpeak[i])
        # From the Q peak, plus 30 ms of margin.
        Remove_L = int(mround(fpt[i, 5] - fpt[i, 4] + 30 * 10 ** (-3) * samplerate))
        # Rightwards by `perc` of the RR interval that FOLLOWS this beat.
        Remove_R = int(mround(RRint[i] * perc))

        if R - Remove_L <= 1:
            # Left clip. Note `<= 1`, where both siblings test `< 1`.
            c = _sigmoid(R + Remove_R, sig.dtype)
            y1 = sig[0]
            y2 = sig[R + Remove_R]  # reads one PAST the window, unguarded.
            sig_killed[0 : R + Remove_R] = (y2 - y1) * c + y1
        elif rpeak[i + 1] + Remove_R > n:
            # Right clip -- the test reads the NEXT beat's R peak while the window is anchored
            # on this one. Tail handler: blanks to the end, covering the skipped beat.
            c = _sigmoid(n - R + Remove_L + 1, sig.dtype)
            y1 = sig[R - Remove_L - 2]
            y2 = sig[-1]
            sig_killed[R - Remove_L - 1 :] = (y2 - y1) * c + y1
        else:
            # The ordinary window.
            c = _sigmoid(1 + Remove_R + Remove_L, sig.dtype)
            y1 = sig[R - Remove_L - 2]
            y2 = sig[R + Remove_R]
            sig_killed[R - Remove_L - 1 : R + Remove_R] = (y2 - y1) * c + y1

    return sig_killed, float(perc)
