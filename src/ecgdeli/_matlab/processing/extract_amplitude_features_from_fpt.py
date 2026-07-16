"""Port of ``ECG_Processing/ExtractAmplitudeFeaturesFromFPT.m``.

Sample the signal at five fiducial points -- P peak, Q peak, R peak, S peak, T peak -- for
every beat of every lead, returning a ``12 x B x 5`` amplitude array. Nothing in ECGdeli
calls this; it is a public feature leaf.

Reads FPT columns 2, 5, 6, 7, 11 (P peak, Q, R, S, T peak) as 1-based sample indices.

Two reproduced MATLAB-isms: the lead count is hard-coded to 12, but the write loop runs to
``size(signal, 2)`` and MATLAB auto-grows the array past 12 (a 15-lead PTB record yields 15
rows), so the true row count is ``max(12, n_leads)``. And out-of-range and sentinel indices
are clamped, not rejected: any index past the signal end pulls back to the last sample, any
index ``<= 0`` pulls up to sample 1 -- which is what the facade's ``out_of_range="clamp"``
reproduces. The clamps run over the whole table before any column is read.

The facade :meth:`ecgdeli.fpt.FPT.amplitudes` is a different contract (NaN for out-of-range,
0-based). Do not unify them.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli.compat import F64

#: MATLAB 1-based column -> 0-based index. P peak, Q, R, S, T peak.
_COLUMNS = (1, 4, 5, 6, 10)
_N_LEADS_OUT = 12  # hard-coded.


def ExtractAmplitudeFeaturesFromFPT(FPT: Sequence[ArrayLike], signal: ArrayLike) -> F64:
    """Amplitude at five fiducials per beat per lead.

    Args:
        FPT: a per-lead sequence of ``N x 13`` FPT tables (the ``FPT_Cell`` of
            ``Annotate_ECG_Multi``). Every table must have the same beat count ``N`` -- which
            is what ``Sync_Beats`` guarantees, at the cost of B35's fabricated rows.
        signal: ``samples x leads``. A vector is one lead.

    Returns:
        ``12 x N x 5`` amplitudes: the third axis is (P peak, Q, R, S, T peak). Rows past the
        real lead count stay zero.
    """
    fpt_cell = [np.asarray(t, dtype=np.float64) for t in FPT]
    # cat along a new 3rd axis: (N beats, 13 columns, L leads).
    fpt_mat = np.stack(fpt_cell, axis=2)

    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim == 1:
        sig = sig.reshape(-1, 1)
    n_samples = sig.shape[0]
    n_beats = fpt_mat.shape[0]

    # Twelve rows preallocated, but the loop below writes up to n_leads, and MATLAB grows the
    # array when that exceeds 12 (a 15-lead PTB record yields 15 rows).
    n_out = max(_N_LEADS_OUT, sig.shape[1])
    feature_12leads: F64 = np.zeros((n_out, n_beats, 5), dtype=np.float64)

    # Clamp the WHOLE table before reading any column, in this order.
    fpt_mat[fpt_mat > n_samples] = n_samples
    fpt_mat[fpt_mat <= 0] = 1.0

    # Loop over the signal's leads (not the FPT's). Indices are 1-based -> `- 1`.
    for lead in range(sig.shape[1]):
        for feat, col in enumerate(_COLUMNS):
            idx = fpt_mat[:, col, lead].astype(np.intp) - 1
            feature_12leads[lead, :, feat] = sig[idx, lead]

    return feature_12leads
