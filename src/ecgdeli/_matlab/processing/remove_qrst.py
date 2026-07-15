"""Port of ``ECG_Processing/Remove_QRST.m``.

Blanks each QRS-T complex with a sigmoid ramp, leaving only the P waves behind, and
returns the fraction of the RR interval it consumed. `P_Detection.m:98` is the caller that
matters; `Get_P_Morphology.m:51,218` is the other.

Three things look like mistakes on first read and only one of them is:

* **The loop stops one beat early** (`:99`, ``1:length(FPT(:,6))-1``), so the final QRST is
  never blanked in place. It is not an oversight -- the last beat has no RR interval after
  it, and the ``elseif`` at `:110` picks it up by extending the *previous* beat's ramp to
  the end of the signal. Together they cover the record.
* **The right-clip test reads the NEXT beat's R peak** (`:110`, ``FPT(i+1,6)``) while
  writing a window anchored on *this* one. Also deliberate, and the mechanism above.
* **`Preselected_Beats_Index` is never read** (B39). It is computed at `:70` and `:80` and
  consumed only by ``length(...)`` in the `:74` test. The comments at `:47-55` describe
  building a template; no template is ever built. On 549 of the 1849 corpus leads the
  fallback does not fire and the entire Poincare block `:56-84` therefore has no effect at
  all -- ``L1``/``L2`` keep the values `:49-50` gave them.

And two that will bite a port rather than a reader: the sigmoid grid ``c`` is a **row**
vector assigned into a column slice (MATLAB does not care; NumPy would broadcast to a 2-D
array), and ``y1``/``y2`` are single samples read from the **original** ``signal``, one
outside each end of the window -- not from the partially-blanked output, the way
`Remove_PQRS` reads them.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._errors import MatlabIndexError, MatlabValueError
from ecgdeli._matlab.processing._shared import poincare_score
from ecgdeli.compat import F64, mlinspace, mmedian, mmin2, mround, mstd

#: `Remove_QRST.m:105,111,117`. The sigmoid is evaluated on [-6, 6]; `Remove_QRS_single.m:88`
#: uses [-7, 7] for the same job. The two are not interchangeable.
_SIGMOID_SPAN = 6.0


def _sigmoid(count: float, dtype: np.dtype[Any]) -> F64:
    """`:105-106` / `:111-112` / `:117-118`, built fresh inside each branch as MATLAB does.

    Two MATLAB semantics live here and neither is optional:

    * ``mlinspace``, because ``count`` goes **negative** on a non-monotone R column and
      MATLAB answers with an empty ramp rather than an error. See compat.

    * PARITY(B40) -- the dtype. ``Remove_QRST`` is the one sibling with no
      ``isa(signal,'double')`` cast, and `P_Detection.m:93-95` can hand it a **single**
      signal. In MATLAB ``single * double`` is **single**: the double operand is demoted and
      the arithmetic happens in single precision. NumPy does the opposite -- ``float32 *
      float64`` promotes to ``float64`` -- so the naive port computes the ramp in double and
      rounds once at the store, where MATLAB rounds at every operation. The results differ
      by one float32 ULP (~1.5e-8), which is 4 orders ABOVE the project tolerance. Demoting
      ``c`` up front reproduces MATLAB's promotion rule exactly.
    """
    xc = mlinspace(-_SIGMOID_SPAN, _SIGMOID_SPAN, count)
    c: F64 = 1.0 / (1.0 + np.exp(-xc))
    return c.astype(dtype, copy=False) if dtype == np.float32 else c


def Remove_QRST(signal: ArrayLike, samplerate: float, FPT: ArrayLike) -> tuple[F64, float]:
    """``Remove_QRST.m:43``: replace every QRS-T complex with a sigmoid ramp.

    Reads FPT columns **5** (Q peak) and **6** (R peak) only.

    Args:
        signal: One lead, as a column vector. Unlike its two siblings this function has
            **no** ``isa(signal,'double')`` cast and **no** ``isvector`` check (B40) -- a
            `single` signal from `P_Detection.m:93-95` is blanked in single precision, and
            a row vector reaches `:115` and throws.
        samplerate: In Hz.
        FPT: The N x 13 fiducial point table, 1-based.

    Returns:
        ``(sig_killed, perc)`` -- the blanked signal, and the fraction of an RR interval
        the blanking consumed. `P_Detection.m:98` names the second output ``ant`` and uses
        it at `:162` to place the P-wave search windows, so it is a fiducial quantity in
        its own right, not a diagnostic.

    Raises:
        MatlabIndexError: When ``FPT`` has fewer than **3** beats. See B41 -- `:57` builds
            an empty Poincare plot and `:60` then indexes its second column.
    """
    sig_in = np.asarray(signal)

    # PARITY(B40): `:43` has NO `isa(signal,'double')` cast and NO `isvector` check -- both
    # siblings have both. A MATLAB ROW vector therefore reaches the blanking loop with
    # `size(signal,1) == 1`, and the first window it writes (`:109`/`:115`/`:121`, all of
    # which subscript rows explicitly as `sig_killed(a:b, 1)`) asks for rows that do not
    # exist. Every row-vector input throws; only *which* line reports it varies with the
    # branch. Measured: `synth__qrst__row_vector` dies at `:115` with
    # `MATLAB:subsassigndimmismatch`. Guarding at entry reproduces the outcome for every
    # input rather than only for that fixture's branch.
    if sig_in.ndim == 2 and sig_in.shape[0] == 1 and sig_in.size > 1:
        raise MatlabValueError(
            "MATLAB:subsassigndimmismatch",
            "Unable to perform assignment because the size of the left side is 0-by-1 "
            "and the size of the right side is 1-by-N.",
        )

    # The `single` half of B40 survives, and is replicated: no cast to double, so a `single`
    # signal from `P_Detection.m:93-95` is blanked in single precision throughout.
    sig = sig_in.ravel()
    fpt = np.asarray(FPT, dtype=np.float64)
    n = sig.size

    # `:49-51`. The template length, from the median RR. `min` here is MATLAB's, which OMITS
    # NaN. `mmin2` is INERT on every path that returns -- B41 throws before a NaN `rr_med`
    # can escape -- and that was measured, not assumed; see compat.mmin2 and PARITY Gate C.
    # It stays because the spelling is what the source says, not because it is load-bearing.
    rr_med = mmedian(np.diff(fpt[:, 5]))
    L1 = float(mround(mmin2(1 / 3 * rr_med, 500 / 1000 * samplerate)))
    L2 = float(mround(mmin2(2 / 3 * rr_med, 1000 / 1000 * samplerate)))

    # `:56-58`. The Poincare plot of consecutive RR intervals.
    RR = np.diff(fpt[:, 5])
    X: F64 = np.column_stack([RR[:-1], RR[1:]]) if RR.size >= 2 else np.zeros((RR.size, 0))

    # PARITY(B41): `:60` reads `X(index,2)`. With fewer than 3 beats there are fewer than 2
    # RR intervals, `X` has no second column, and MATLAB throws
    # `MATLAB:badsubscript` -- "Index in position 2 exceeds array bounds" -- from this line.
    # Measured, both doors (goldens `synth__qrst__one_beat`, `synth__qrst__two_beat`).
    #
    # This is a live crash path, not a curiosity: `P_Detection.m:98` calls this function
    # unguarded, so any lead where QRS_Detection finds two beats or fewer takes down P
    # detection with it. Replicated; no fix behind the flag, because there is no evidence
    # what the author would have wanted `perc` to be for a rhythm with no rhythm.
    if X.shape[1] < 2:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            "Index in position 2 exceeds array bounds.",
        )

    # `:58-69`. Two passes, re-centring on the survivors. `index` starts as an integer
    # RANGE and becomes a LOGICAL mask after the first pass -- both index `X` in MATLAB, so
    # the change of kind is invisible there and must be spelled out here.
    index: np.ndarray = np.arange(X.shape[0])
    SCORE: F64 = np.zeros((0, 2))
    Thl1 = Thl2 = np.nan
    for _ in range(2):
        SCORE = poincare_score(X, index)
        D1 = np.abs(SCORE[:, 0])
        D2 = np.abs(SCORE[:, 1])
        Thl1 = 2.5 * float(mstd(D1))
        Thl2 = 0.7 * float(mstd(D2))
        # ruff reads the MATLAB names `D1`/`D2` as constants and calls this a Yoda
        # condition (SIM300). It is not; the uppercase is `Remove_QRST.m:61-62`, and
        # SIM300 is waived for `_matlab/**` in pyproject for exactly this transliteration.
        index = (D1 < Thl1) & (D2 < Thl2)
        # `:66`. `all([])` is TRUE in MATLAB, so an empty mask breaks out here too.
        if bool(np.all(~index)):
            break

    # `:70,74`. `Preselected_Beats_Index` is B39 -- computed, and read only for its length.
    Preselected_Beats_Index = np.flatnonzero(index) + 1
    if Preselected_Beats_Index.size < 1 / 3 * fpt.shape[0]:
        # `:75-79`. Two arms, and real data takes both: the all-rejected arm on 276 corpus
        # leads and the else arm on 1024. Note `>=` / `<=` -- INCLUSIVE, and that is what
        # makes the ULP in `poincare_score` decisive. See E27.
        if bool(np.all(~index)):
            index = (SCORE[:, 0] >= -Thl1) & (SCORE[:, 1] <= Thl2)
        else:
            index = (SCORE[:, 0] >= SCORE[index, 0].min()) & (SCORE[:, 1] <= SCORE[index, 1].max())
        # `:81-83`. L1 is recomputed identically -- only L2 moves, from the global RR median
        # to the median of the SELECTED beats' second RR. `median` of an empty selection is
        # NaN, which `mmin2` then discards in favour of the sample-rate cap.
        L1 = float(mround(mmin2(1 / 3 * rr_med, 500 / 1000 * samplerate)))
        sel = X[index, 1]
        sel_med = mmedian(sel)
        L2 = float(mround(mmin2(2 / 3 * sel_med, 1000 / 1000 * samplerate)))

    # `:86-88`. `TemplateLength` and `posRpeak` are aliases; the whole block reduces to
    # perc = (L2 - 0.05*fs) / (L1 + L2 + 1).
    L = L1 + L2 + 1
    TemplateLength = L
    posRpeak = L1 + 1
    perc = (TemplateLength - posRpeak - 0.05 * samplerate) / TemplateLength

    # `:91-95`. `circshift` then drop the first element == `diff(rpeak)`; MATLAB's spelling
    # leaves a garbage first entry that `:95` immediately discards.
    sig_killed: F64 = np.array(sig, copy=True)
    rpeak = fpt[:, 5]
    RRint = np.diff(rpeak)

    # `:99`. One beat short of the end -- see the module docstring.
    for i in range(fpt.shape[0] - 1):
        R = int(rpeak[i])
        # `:100`. From the Q peak, plus 30 ms of margin.
        Remove_L = int(mround(fpt[i, 5] - fpt[i, 4] + 30 * 10 ** (-3) * samplerate))
        # `:102`. And rightwards by `perc` of the RR interval that FOLLOWS this beat.
        Remove_R = int(mround(RRint[i] * perc))

        if R - Remove_L <= 1:
            # `:104-109`. Left clip. Note `<= 1`, where both siblings test `< 1`.
            c = _sigmoid(R + Remove_R, sig.dtype)
            y1 = sig[0]
            y2 = sig[R + Remove_R]  # `:108` reads one PAST the window, unguarded.
            sig_killed[0 : R + Remove_R] = (y2 - y1) * c + y1
        elif rpeak[i + 1] + Remove_R > n:
            # `:110-115`. Right clip -- and the test reads the NEXT beat's R peak while the
            # window is anchored on this one. This is the tail handler: it blanks from here
            # to the end of the record, which is how the beat the loop skips gets covered.
            c = _sigmoid(n - R + Remove_L + 1, sig.dtype)
            y1 = sig[R - Remove_L - 2]
            y2 = sig[-1]
            sig_killed[R - Remove_L - 1 :] = (y2 - y1) * c + y1
        else:
            # `:116-121`. The ordinary window.
            c = _sigmoid(1 + Remove_R + Remove_L, sig.dtype)
            y1 = sig[R - Remove_L - 2]
            y2 = sig[R + Remove_R]
            sig_killed[R - Remove_L - 1 : R + Remove_R] = (y2 - y1) * c + y1

    return sig_killed, float(perc)
