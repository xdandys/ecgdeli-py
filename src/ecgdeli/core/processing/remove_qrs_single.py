"""Port of ``ECG_Processing/Remove_QRS_single.m``.

Blanks each QRS complex with a sigmoid ramp and additionally reports the gaps BETWEEN the
ramps. Nothing in the toolbox calls it -- upstream dead code, ported anyway.

It reads like remove_pqrs but differs in six ways: baseline removal is commented out here;
the sigmoid spans [-7, 7] not [-6, 6]; ``Remove_L`` is R/6 (not R/3) for beat 1 and the
previous beat's unrounded R-minus-onset width thereafter; ``Remove_R`` is 60 ms (not 80)
with no S peak and the median S-R over ALL beats otherwise; and it returns three outputs.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._errors import MatlabIndexError
from ecgdeli._fidelity import fix_active
from ecgdeli.compat import F64, mlinspace, mmedian, mround

#: Seven, not remove_pqrs's six.
_SIGMOID_SPAN = 7.0


def remove_qrs_single(signal: ArrayLike, samplerate: float, FPT: ArrayLike) -> tuple[F64, F64, F64]:
    """Blank every QRS complex, and report the gaps between.

    Reads FPT columns 4 (QRS onset), 6 (R peak) and 7 (S peak).

    Args:
        signal: One lead, row or column. Unlike remove_pqrs a row vector does not throw here
            (the baseline block that kills it there is commented out), so it runs to
            completion and returns a corrupted ``intervalSigmoid``. See B38.
        samplerate: In Hz.
        FPT: The N x 13 fiducial point table, 1-based.

    Returns:
        ``(replaced_signal, intervalSigmoid, intervalNotSigmoid)``. The signal is NOT
        baseline-removed. ``intervalNotSigmoid`` is the complement of ``intervalSigmoid`` --
        the untouched stretches between ramps -- and carries ``[NaN, NaN]`` on the right-clip
        branch.

    Raises:
        MatlabIndexError: B7b. See below.
    """
    sig_in = np.asarray(signal)

    # Cast to double, reject a matrix. There is NO baseline removal after this -- the block
    # remove_pqrs runs is commented out line by line.
    if sig_in.ndim > 2 or sig_in.size == 0 or (sig_in.ndim == 2 and min(sig_in.shape) != 1):
        raise ValueError("The input ECG signal must be a vector!")

    # PARITY(B38): the right-clip interval end is written as `size(replaced_signal,1)`, which
    # for a MATLAB row vector is 1 -- an interval that ends before it starts. `isvector`
    # accepts the orientation. remove_pqrs has the same defect but throws first instead.
    is_row = bool(sig_in.ndim == 2 and sig_in.shape[0] == 1 and sig_in.size > 1)
    matlab_rows = 1 if is_row else sig_in.size

    sig: F64 = np.asarray(sig_in, dtype=np.float64).ravel()
    fpt = np.asarray(FPT, dtype=np.float64)
    n_beats = fpt.shape[0]

    replaced_signal: F64 = sig.copy()
    intervalSigmoid: F64 = np.full((n_beats, 2), np.nan)
    intervalNotSigmoid: F64 = np.full((n_beats, 2), np.nan)
    n = sig.size

    for i in range(n_beats):
        R = int(fpt[i, 5])

        # A SIXTH of the R position for beat 1; for every later beat the PREVIOUS beat's
        # R-minus-onset width, raw with no `round`. That opens B7b's wider door: a 0 in
        # column 4 makes `Remove_L` the whole of the previous R.
        Remove_L = int(mround(1 / 6 * fpt[i, 5])) if i == 0 else int(fpt[i - 1, 5] - fpt[i - 1, 3])

        # 60 ms, not remove_pqrs's 80 -- and the else arm takes the median of `S - R` across
        # ALL beats, so it is the same width for every beat in the record.
        if not fpt[i, 6]:
            Remove_R = int(mround(60e-3 * samplerate))
        else:
            offs = mmedian(fpt[:, 6] - fpt[:, 5])
            Remove_R = int(mround(offs + 40e-3 * samplerate))

        n1 = int(np.ceil(samplerate * 10e-3))
        n2 = int(np.ceil(samplerate * 10e-3))
        # `mlinspace`, not `np.linspace`: the count goes NEGATIVE on a non-monotone R
        # column, where MATLAB yields an empty ramp and NumPy raises. See compat.
        xc = mlinspace(-_SIGMOID_SPAN, _SIGMOID_SPAN, Remove_L + Remove_R + 1)
        c = 1.0 / (1.0 + np.exp(-xc))

        if R - Remove_L < 1:
            # Left clip.
            PQRS = replaced_signal[0 : R + Remove_R]
            y1 = float(np.mean(PQRS[:n1]))
            y2 = float(np.mean(PQRS[PQRS.size - n2 :]))
            replaced_signal[0 : R + Remove_R] = (y2 - y1) * c[c.size - PQRS.size :] + y1
            intervalSigmoid[i, 0] = 1
            intervalSigmoid[i, 1] = R + Remove_R
            intervalNotSigmoid[i, 0] = R + Remove_R + 1

            # PARITY(B7b): the left-clip branch reads `FPT(i+1,6)` with no bounds test, while
            # branch 3 guards the identical expression with `if i ~= size(FPT,1)`. Two doors
            # reach it: beat 1 with the column-6 sentinel (R == 0), and a later beat where a
            # 0 in column 4 plus a backward-stepping R column reaches it with no sentinel.
            # Both throw `MATLAB:badsubscript`. `fixed` borrows branch 3's guard.
            if i < n_beats - 1:
                intervalNotSigmoid[i, 1] = fpt[i + 1, 5] - Remove_L
            elif not fix_active("B7b"):
                raise MatlabIndexError(
                    "MATLAB:badsubscript",
                    f"Index in position 1 exceeds array bounds. Index must not exceed {n_beats}.",
                )
            else:
                intervalNotSigmoid[i, 1] = matlab_rows

        elif R + Remove_R > n:
            # Right clip. The only branch that leaves the third output NaN -- there is no
            # "next" interval to describe.
            PQRS = replaced_signal[R - Remove_L - 1 :]
            y1 = float(np.mean(PQRS[:n1]))
            y2 = float(np.mean(PQRS[PQRS.size - n2 :]))
            replaced_signal[R - Remove_L - 1 :] = (y2 - y1) * c[: PQRS.size] + y1
            intervalSigmoid[i, 0] = R - Remove_L
            intervalSigmoid[i, 1] = matlab_rows  # B38
            intervalNotSigmoid[i, 0] = np.nan
            intervalNotSigmoid[i, 1] = np.nan

        else:
            # The ordinary window -- and the guard B7b is missing.
            PQRS = replaced_signal[R - Remove_L - 1 : R + Remove_R]
            y1 = float(np.mean(PQRS[:n1]))
            y2 = float(np.mean(PQRS[PQRS.size - n2 :]))
            replaced_signal[R - Remove_L - 1 : R + Remove_R] = (y2 - y1) * c + y1
            intervalSigmoid[i, 0] = R - Remove_L
            intervalSigmoid[i, 1] = R + Remove_R
            intervalNotSigmoid[i, 0] = R + Remove_R + 1
            if i != n_beats - 1:
                intervalNotSigmoid[i, 1] = fpt[i + 1, 5] - Remove_L
            else:
                intervalNotSigmoid[i, 1] = matlab_rows  # B38 again

    return replaced_signal, intervalSigmoid, intervalNotSigmoid
