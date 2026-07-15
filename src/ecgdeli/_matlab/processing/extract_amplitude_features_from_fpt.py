"""Port of ``ECG_Processing/ExtractAmplitudeFeaturesFromFPT.m``.

Sample the signal at five fiducial points -- P peak, Q peak, R peak, S peak, T peak -- for
every beat of every lead, returning a ``12 x B x 5`` amplitude array. **Nothing in ECGdeli
calls this**; it is a public feature leaf, invoked by ``Annotate_ExampleECG.m`` after
``Annotate_ECG_Multi``. Ported under D2.

Reads FPT columns **2, 5, 6, 7, 11** (P peak, Q, R, S, T peak) as 1-based sample indices.

Two MATLAB-isms are load-bearing and are reproduced exactly:

* **The lead count is hard-coded to 12** (``.m:48``: ``zeros(12, ...)``). A 2-lead record still
  gets a 12-row output whose last ten rows stay zero -- they are *not* trimmed to the real lead
  count. But the write loop runs to ``size(signal, 2)``, so a **15-lead** PTB record (12 + Frank)
  makes MATLAB **auto-grow** the array to 15 rows -- measured (amp is ``15 x N x 5`` there). So
  the true row count is ``max(12, n_leads)``, not a flat 12. Reproduced so the shape matches.
* **Out-of-range and sentinel indices are clamped, not rejected** (``.m:49-50``). Any index past
  the signal end is pulled back to the last sample; any index ``<= 0`` (the ``0`` "not detected"
  sentinel, or a negative) is pulled up to sample 1. This is why the facade's
  :meth:`FPT.amplitudes` offers ``out_of_range="clamp"`` -- it is reproducing *this* line. The
  clamps run over the **whole** ``FPT_mat`` before any column is read, so they also touch columns
  this function never samples; that is harmless and faithful.

The facade :meth:`ecgdeli.fpt.FPT.amplitudes` is a *different* contract (NaN for out-of-range,
0-based). Do not unify them -- see PARITY D-fpt-1.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli.compat import F64

#: `.m:53-57`, MATLAB 1-based column -> 0-based index. P peak, Q, R, S, T peak.
_COLUMNS = (1, 4, 5, 6, 10)
_N_LEADS_OUT = 12  # `.m:48`, hard-coded.


def ExtractAmplitudeFeaturesFromFPT(FPT: Sequence[ArrayLike], signal: ArrayLike) -> F64:
    """``ExtractAmplitudeFeaturesFromFPT.m:42``: amplitude at five fiducials per beat per lead.

    Args:
        FPT: a per-lead sequence of ``N x 13`` FPT tables (the ``FPT_Cell`` of
            ``Annotate_ECG_Multi``). Every table must have the same beat count ``N`` -- which
            is what ``Sync_Beats`` guarantees, at the cost of B35's fabricated rows.
        signal: ``samples x leads``. A vector is one lead.

    Returns:
        ``12 x N x 5`` amplitudes: the third axis is (P peak, Q, R, S, T peak). Rows past the
        real lead count stay zero (``.m:48``).
    """
    fpt_cell = [np.asarray(t, dtype=np.float64) for t in FPT]
    # `.m:46`. cat along a new 3rd axis: (N beats, 13 columns, L leads).
    fpt_mat = np.stack(fpt_cell, axis=2)

    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim == 1:
        sig = sig.reshape(-1, 1)
    n_samples = sig.shape[0]
    n_beats = fpt_mat.shape[0]

    # `.m:48`. Twelve rows preallocated, but the loop below writes up to `size(signal, 2)`, and
    # MATLAB grows the array when that exceeds 12 (a 15-lead PTB record yields 15 rows).
    n_out = max(_N_LEADS_OUT, sig.shape[1])
    feature_12leads: F64 = np.zeros((n_out, n_beats, 5), dtype=np.float64)

    # `.m:49-50`. Clamp the WHOLE table before reading any column, in this order.
    fpt_mat[fpt_mat > n_samples] = n_samples
    fpt_mat[fpt_mat <= 0] = 1.0

    # `.m:52-58`. Loop over the signal's leads (not the FPT's). Indices are 1-based -> `- 1`.
    for lead in range(sig.shape[1]):
        for feat, col in enumerate(_COLUMNS):
            idx = fpt_mat[:, col, lead].astype(np.intp) - 1
            feature_12leads[lead, :, feat] = sig[idx, lead]

    return feature_12leads
