"""Port of ``ECG_Processing/Remove_QRS_single.m``.

Blanks each QRS complex with a sigmoid ramp and additionally reports the *gaps between* the
ramps. **Nothing in the toolbox calls it** -- it is upstream dead code, ported because D2
says port everything, and because "nothing calls it" and "nothing will" are different
claims (the same reasoning that put `l_operator` in the tree).

That has a consequence worth stating plainly: this function had **no ground truth of any
kind** before Stage 6 -- no caller, hence no checkpoint, hence not one byte in the 9.4 GB
deep sweep -- and its third output, ``intervalNotSigmoid``, had never been observed by
anything. `tools/matlab/gen_stage6_goldens.m` bought it while the licence was still alive.

It reads like `Remove_PQRS` with a rename. It is not:

===================  ======================  ==============================
\\                    ``Remove_PQRS``         ``Remove_QRS_single``
===================  ======================  ==============================
baseline removal     live (`:52-57`)         **commented out** (`:54-59`)
sigmoid span         ``linspace(-6,6,...)``  ``linspace(-7,7,...)``
``Remove_L``, i=1    ``round(R/3)``          ``round(R/6)``
``Remove_L``, i>1    ``round((R_i-R_i-1)/3)``  ``FPT(i-1,6)-FPT(i-1,4)``, unrounded
``Remove_R``, S=0    ``round(80e-3*fs)``     ``round(60e-3*fs)``
``Remove_R``, else   per-beat ``S-R``        ``median(S-R)`` over ALL beats
outputs              2                       3
===================  ======================  ==============================

Six differences, ~35 lines of body. A shared helper parameterised over all six would also
have to parameterise B7b, which exists *only* as a difference between two branches of this
one function -- and a bug you have to deliberately reintroduce is a bug that will quietly
stop being reintroduced.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._errors import MatlabIndexError
from ecgdeli._fidelity import strict_matlab
from ecgdeli.compat import F64, mlinspace, mmedian, mround

#: `Remove_QRS_single.m:88`. Seven, not `Remove_PQRS`'s six.
_SIGMOID_SPAN = 7.0


def Remove_QRS_single(signal: ArrayLike, samplerate: float, FPT: ArrayLike) -> tuple[F64, F64, F64]:
    """``Remove_QRS_single.m:44``: blank every QRS complex, and report the gaps between.

    Reads FPT columns **4** (QRS onset), **6** (R peak) and **7** (S peak).

    Args:
        signal: One lead, row or column. Unlike `Remove_PQRS` a row vector does **not**
            throw here -- the baseline block that kills it there is commented out -- so it
            runs to completion and returns a corrupted ``intervalSigmoid``. See B38.
        samplerate: In Hz.
        FPT: The N x 13 fiducial point table, 1-based.

    Returns:
        ``(replaced_signal, intervalSigmoid, intervalNotSigmoid)``. The signal is **not**
        baseline-removed (`:54-59` is commented out). ``intervalNotSigmoid`` is the
        complement of ``intervalSigmoid`` -- the untouched stretches between ramps -- and
        carries ``[NaN, NaN]`` on the right-clip branch (`:107-108`). Across the whole
        corpus that happens 85 times.

    Raises:
        MatlabIndexError: B7b. See below.
    """
    sig_in = np.asarray(signal)

    # `:47-52`. Cast to double, reject a matrix. There is NO baseline removal after this --
    # `:54-59` is the same block `Remove_PQRS` runs, commented out line by line.
    if sig_in.ndim > 2 or sig_in.size == 0 or (sig_in.ndim == 2 and min(sig_in.shape) != 1):
        raise ValueError("The input ECG signal must be a vector!")

    # PARITY(B38): `:106` and `:120` write `size(replaced_signal,1)` as the right-clip
    # interval end. For a MATLAB ROW vector that is **1** -- an interval that ends 9929
    # samples before it starts. `:50` tests `isvector` and happily accepts the orientation.
    # Measured on `synth__qrs_single__row_vector`: MATLAB returns
    # `intervalSigmoid(4,:) == [9930, 1]`. `Remove_PQRS` has the identical defect at `:99`
    # but never reaches it, because its baseline block throws first -- so the same bug
    # presents as a crash in one sibling and as silent corruption in the other.
    is_row = bool(sig_in.ndim == 2 and sig_in.shape[0] == 1 and sig_in.size > 1)
    matlab_rows = 1 if is_row else sig_in.size

    sig: F64 = np.asarray(sig_in, dtype=np.float64).ravel()
    fpt = np.asarray(FPT, dtype=np.float64)
    n_beats = fpt.shape[0]

    # `:61-64`.
    replaced_signal: F64 = sig.copy()
    intervalSigmoid: F64 = np.full((n_beats, 2), np.nan)
    intervalNotSigmoid: F64 = np.full((n_beats, 2), np.nan)
    n = sig.size

    for i in range(n_beats):
        R = int(fpt[i, 5])

        # `:73-77`. A SIXTH of the R position for beat 1 -- and for every later beat, the
        # PREVIOUS beat's R-minus-QRS-onset width, taken raw with no `round`. That second
        # form is what opens B7b's wider door: a 0 in column 4 makes `Remove_L` the whole of
        # the previous R.
        Remove_L = int(mround(1 / 6 * fpt[i, 5])) if i == 0 else int(fpt[i - 1, 5] - fpt[i - 1, 3])

        # `:78-83`. 60 ms, not `Remove_PQRS`'s 80 -- and the else arm takes the median of
        # `S - R` across ALL beats, so it is the same width for every beat in the record.
        if not fpt[i, 6]:
            Remove_R = int(mround(60e-3 * samplerate))
        else:
            offs = mmedian(fpt[:, 6] - fpt[:, 5])
            Remove_R = int(mround(offs + 40e-3 * samplerate))

        # `:86-89`.
        n1 = int(np.ceil(samplerate * 10e-3))
        n2 = int(np.ceil(samplerate * 10e-3))
        # `mlinspace`, not `np.linspace`: the count goes NEGATIVE on a non-monotone R
        # column, where MATLAB yields an empty ramp and NumPy raises. See compat.
        xc = mlinspace(-_SIGMOID_SPAN, _SIGMOID_SPAN, Remove_L + Remove_R + 1)
        c = 1.0 / (1.0 + np.exp(-xc))

        if R - Remove_L < 1:
            # `:91-99`. Left clip.
            PQRS = replaced_signal[0 : R + Remove_R]
            y1 = float(np.mean(PQRS[:n1]))
            y2 = float(np.mean(PQRS[PQRS.size - n2 :]))
            replaced_signal[0 : R + Remove_R] = (y2 - y1) * c[c.size - PQRS.size :] + y1
            intervalSigmoid[i, 0] = 1
            intervalSigmoid[i, 1] = R + Remove_R
            intervalNotSigmoid[i, 0] = R + Remove_R + 1

            # PARITY(B7b): `:99` reads `FPT(i+1,6)` with no bounds test. Branch 3 (`:117`)
            # guards the IDENTICAL expression with `if i ~= size(FPT,1)`. So the bug is not
            # a missing idea -- the sibling branch twelve lines down is its specification.
            #
            # Two doors reach it, and PARITY's E4 correction found only the first:
            #   i == 1  : `Remove_L = round(R/6)`, so `R - Remove_L < 1` iff `R == 0` -- the
            #             column-6 "not detected" sentinel. (E4's whole point was that a
            #             *realistic* single beat does NOT throw; `synth`/`b7b__real_beat`
            #             is the negative control that keeps that honest.)
            #   i > 1   : `Remove_L = FPT(i-1,6) - FPT(i-1,4)`, so a 0 in column **4** plus
            #             an R column that steps backwards reaches it with NO sentinel in
            #             column 6 at all. `b7b__nonmonotone_last` is that door, and it is
            #             the wider one.
            # Both measured; both throw `MATLAB:badsubscript` from `:99`.
            #
            # `fixed` borrows branch 3's guard verbatim. That is a repair, not an invention.
            if i < n_beats - 1:
                intervalNotSigmoid[i, 1] = fpt[i + 1, 5] - Remove_L
            elif strict_matlab():
                raise MatlabIndexError(
                    "MATLAB:badsubscript",
                    f"Index in position 1 exceeds array bounds. Index must not exceed {n_beats}.",
                )
            else:
                intervalNotSigmoid[i, 1] = matlab_rows

        elif R + Remove_R > n:
            # `:100-108`. Right clip. This is the only branch that leaves the third output
            # as NaN -- deliberately, since there is no "next" interval to describe.
            PQRS = replaced_signal[R - Remove_L - 1 :]
            y1 = float(np.mean(PQRS[:n1]))
            y2 = float(np.mean(PQRS[PQRS.size - n2 :]))
            replaced_signal[R - Remove_L - 1 :] = (y2 - y1) * c[: PQRS.size] + y1
            intervalSigmoid[i, 0] = R - Remove_L
            intervalSigmoid[i, 1] = matlab_rows  # B38
            intervalNotSigmoid[i, 0] = np.nan
            intervalNotSigmoid[i, 1] = np.nan

        else:
            # `:109-122`. The ordinary window -- and the guard B7b is missing.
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
