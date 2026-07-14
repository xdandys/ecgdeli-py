"""Port of ``ECG_Processing/Remove_PQRS.m``.

Blanks P wave and QRS complex with a sigmoid ramp, leaving only the T waves behind.
`T_Detection.m:65` calls it first thing; `Check_T_Wave.m:77` calls it too, but *after*
filtering, so it baseline-removes an already-baseline-removed signal.

Two things a reader will want to unify with `Remove_QRS_single`, and must not:

* **The baseline block at `:52-57` is live here and commented out there.** It is also
  peculiar in its own right -- the second `ECG_Baseline_Removal` is fed the *baseline* the
  first one produced, not the signal, so it smooths the baseline estimate rather than the
  ECG. That is what the source does, and `T_Detection.m:67-72` then baseline-removes the
  result all over again.
* **The sigmoid spans [-6, 6] here and [-7, 7] there**, and the widths are computed by
  different formulae from different FPT columns. They are twins by appearance only; see
  `remove_qrs_single.py`.

And the trap that a vectorising rewrite would walk straight into: ``y1``/``y2`` are means of
the first/last few samples of the window read out of ``replaced_signal`` -- the array being
**mutated in place** -- not out of the input. Beat *i*'s anchors can therefore sit on
samples beat *i-1* already blanked. The loop is sequential and must stay sequential.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._errors import MatlabError
from ecgdeli._matlab.filtering import ECG_Baseline_Removal
from ecgdeli.compat import F64, mlinspace, mround

#: `Remove_PQRS.m:83`. `Remove_QRS_single.m:88` uses [-7, 7]. Not interchangeable: swapping
#: them moves the blanked signal by 1.4e-01 and `intervalSigmoid` not at all.
_SIGMOID_SPAN = 6.0

#: `:53,55`. The two median-filter windows, in seconds, and the overlap they share.
_BASELINE_W1 = 750e-3
_BASELINE_W2 = 2.0
_BASELINE_OVERLAP = 0.75


def Remove_PQRS(signal: ArrayLike, samplerate: float, FPT: ArrayLike) -> tuple[F64, F64]:
    """``Remove_PQRS.m:42``: replace every P wave and QRS complex with a sigmoid ramp.

    Reads FPT columns **6** (R peak) and **7** (S peak) only.

    Args:
        signal: One lead. MATLAB accepts a row *or* a column (`:48` tests ``isvector`` and
            does not transpose) -- but a row vector never survives `:54`, see Raises.
        samplerate: In Hz.
        FPT: The N x 13 fiducial point table, 1-based.

    Returns:
        ``(replaced_signal, intervalSigmoid)``. The signal is **baseline-removed** as well
        as blanked -- the function does that itself, which is easy to miss and is why
        `T_Detection` ends up doing it twice. ``intervalSigmoid`` is N x 2, the [start, end]
        of each beat's ramp, 1-based; `T_Detection.m:293,411` reads column 1 of row i+1 to
        stop its T-wave windows running into the next QRS.

    Raises:
        ValueError: `:49`, a non-vector signal.
        MatlabError: A **row** vector. `:54` hands it to `ECG_Baseline_Removal`, whose
            `pchip` needs at least two points along the first dimension and gets one.
            Measured: `MATLAB:chckxy:NotEnoughPts` from `ECG_Baseline_Removal.m:92`.
            So `:48`'s `isvector` check accepts an orientation the very next line rejects.
    """
    sig_in = np.asarray(signal)

    # `:45-50`. Cast, then reject a matrix.
    if sig_in.ndim > 2 or sig_in.size == 0 or (sig_in.ndim == 2 and min(sig_in.shape) != 1):
        raise ValueError("The input ECG signal must be a vector!")

    # PARITY(B38): `:48` waves a row vector through and `:54` kills it. Measured on
    # `synth__pqrs__row_vector`. (Its sibling `Remove_QRS_single` has this same block
    # COMMENTED OUT, so a row vector survives there -- and corrupts `intervalSigmoid`
    # instead of throwing. Same defect, two completely different symptoms.)
    if sig_in.ndim == 2 and sig_in.shape[0] == 1 and sig_in.size > 1:
        raise MatlabError(
            "MATLAB:chckxy:NotEnoughPts",
            "The first two inputs must have at least two elements.",
        )

    sig: F64 = np.asarray(sig_in, dtype=np.float64).ravel()
    fpt = np.asarray(FPT, dtype=np.float64)

    # `:52-57`. Two passes -- and the second is fed `baseline`, not `signal`. Read it twice:
    # it smooths the first pass's baseline ESTIMATE with a 2 s window, then subtracts that.
    _, baseline = ECG_Baseline_Removal(sig, samplerate, _BASELINE_W1, _BASELINE_OVERLAP)
    _, baseline = ECG_Baseline_Removal(
        np.ravel(baseline), samplerate, _BASELINE_W2, _BASELINE_OVERLAP
    )
    sig = sig - np.ravel(baseline)

    # `:59-61`.
    replaced_signal: F64 = sig.copy()
    intervalSigmoid: F64 = np.full((fpt.shape[0], 2), np.nan)
    n = sig.size

    # `:66`. Every beat, unlike `Remove_QRST`, which stops one short.
    for i in range(fpt.shape[0]):
        R = int(fpt[i, 5])

        # `:69-73`. A third of the RR interval before the R peak; for the first beat, a
        # third of its absolute position, which is a proxy for an RR it does not have.
        if i == 0:
            Remove_L = int(mround(1 / 3 * fpt[i, 5]))
        else:
            Remove_L = int(mround(1 / 3 * (fpt[i, 5] - fpt[i - 1, 5])))

        # `:74-78`. `~FPT(i,7)` is the "S peak not detected" test -- column 7 carrying the
        # 0 sentinel. No corpus record reaches it (0 of 28,574 beats); `synth__pqrs__s_zero`
        # is the only thing that does, and it is why that fixture exists.
        if not fpt[i, 6]:
            Remove_R = int(mround(80e-3 * samplerate))
        else:
            Remove_R = int(mround(fpt[i, 6] - fpt[i, 5] + 50e-3 * samplerate))

        # `:81-84`.
        n1 = int(np.ceil(samplerate * 10e-3))
        n2 = int(np.ceil(samplerate * 10e-3))
        # `mlinspace`, not `np.linspace`: the count goes NEGATIVE on a non-monotone R
        # column, where MATLAB yields an empty ramp and NumPy raises. See compat.
        xc = mlinspace(-_SIGMOID_SPAN, _SIGMOID_SPAN, Remove_L + Remove_R + 1)
        c = 1.0 / (1.0 + np.exp(-xc))

        # Every `PQRS` below is read from `replaced_signal` -- the array this loop is
        # mutating -- so the anchors of a beat whose window overlaps its predecessor's are
        # taken from already-blanked samples. Sequential by construction. Do not vectorise.
        if R - Remove_L < 1:
            # `:86-92`. Left clip. Reachable only with the column-6 sentinel on beat 1:
            # for i == 1, `R - round(R/3) < 1` iff `R == 0` (R = 1 gives 1 - 0 = 1, which is
            # not < 1), and for i > 1 the width goes NEGATIVE when the R column steps back,
            # which only widens the window. 0 of 28,574 corpus beats; see
            # `synth__pqrs__left_clip`.
            PQRS = replaced_signal[0 : R + Remove_R]
            y1 = float(np.mean(PQRS[:n1]))
            y2 = float(np.mean(PQRS[PQRS.size - n2 :]))
            # `:90`. The ramp is RIGHT-aligned -- its tail, not its head, covers the window.
            replaced_signal[0 : R + Remove_R] = (y2 - y1) * c[c.size - PQRS.size :] + y1
            intervalSigmoid[i, 0] = 1
            intervalSigmoid[i, 1] = R + Remove_R
        elif R + Remove_R > n:
            # `:93-99`. Right clip; the ramp is LEFT-aligned.
            PQRS = replaced_signal[R - Remove_L - 1 :]
            y1 = float(np.mean(PQRS[:n1]))
            y2 = float(np.mean(PQRS[PQRS.size - n2 :]))
            replaced_signal[R - Remove_L - 1 :] = (y2 - y1) * c[: PQRS.size] + y1
            intervalSigmoid[i, 0] = R - Remove_L
            # `:99` writes `size(replaced_signal,1)` -- see B38 in the docstring.
            intervalSigmoid[i, 1] = replaced_signal.size
        else:
            # `:100-106`. The ordinary window.
            PQRS = replaced_signal[R - Remove_L - 1 : R + Remove_R]
            y1 = float(np.mean(PQRS[:n1]))
            y2 = float(np.mean(PQRS[PQRS.size - n2 :]))
            replaced_signal[R - Remove_L - 1 : R + Remove_R] = (y2 - y1) * c + y1
            intervalSigmoid[i, 0] = R - Remove_L
            intervalSigmoid[i, 1] = R + Remove_R

    return replaced_signal, intervalSigmoid
