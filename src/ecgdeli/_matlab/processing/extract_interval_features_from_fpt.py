"""Port of ``ECG_Processing/ExtractIntervalFeaturesFromFPT.m``.

Timing features from an FPT: per-lead durations/intervals (``L x B x 7``) and a
cross-lead synchronised summary (``B x 8``, the extra column being the Framingham QTc).
**Nothing in ECGdeli calls this**; it is a public feature leaf, invoked by
``Annotate_ExampleECG.m`` after ``Annotate_ECG_Multi``. Ported under D2.

**B25 -- the samples-to-milliseconds factor is hard-coded to ``2.*`` (`.m:53-85`).** That is
correct only at ``fs = 500`` (1000 ms / 500 samples = 2 ms/sample); on the bundled 1000 Hz
example every duration comes out **2x too long**. The function has no ``samplerate`` argument at
all -- the bug is that it *cannot* know the rate, so it assumes one. This is the one Stage-10
defect that gets a ``fixed`` arm: pass ``samplerate`` and, under ``set_fidelity("fixed")``, the
factor becomes the true ``1000/fs``. In the default ``"matlab"`` mode the argument is ignored and
the ``2.*`` is reproduced verbatim.

Two more MATLAB-isms, both reproduced:

* **The last beat's RR is a duplicate of the previous one** (`.m:60,84`): ``diff`` yields one
  fewer value than there are beats, and the gap is filled by copying, not by NaN.
* **Sync features drop annotations ``< 5`` to NaN first** (`.m:63`), which then flow through
  ``maxk``/``mink`` (NaN-last) so a lead that failed a wave does not corrupt the cross-lead
  statistic. The **leadwise** block runs *before* this mask, so it still sees the raw ``0``
  sentinels -- e.g. an undetected P gives a P-wave duration of ``2*(0-0) = 0``. Faithful.

The facade :meth:`ecgdeli.fpt.FPT.intervals` is a *different* contract (real ``fs``, last RR is
NaN). Do not unify them -- see PARITY D-fpt-2.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._fidelity import strict_matlab
from ecgdeli.compat import F64, maxk, mink

_STRICT_FACTOR = 2.0  # PARITY(B25): `.m:53-85`'s hard-coded `2.*` -- assumes fs = 500 Hz.


def _ms_per_sample(samplerate: float | None) -> float:
    """The samples->ms factor. B25's ``2.*`` by default; the true rate under ``fixed``."""
    if strict_matlab():
        # PARITY(B25): ignore the real rate and reproduce the fs=500 assumption.
        return _STRICT_FACTOR
    if samplerate is None:
        raise ValueError(
            "ExtractIntervalFeaturesFromFPT: fixed fidelity repairs B25 by using the true "
            "samples->ms factor 1000/fs, so it needs `samplerate`. Pass it, or use "
            'set_fidelity("matlab") to reproduce the hard-coded 2.* factor.'
        )
    return 1000.0 / float(samplerate)


def ExtractIntervalFeaturesFromFPT(
    FPT: Sequence[ArrayLike],
    FPT_MultiChannel: ArrayLike,
    samplerate: float | None = None,
) -> tuple[F64, F64]:
    """``ExtractIntervalFeaturesFromFPT.m:48``: timing features, lead-wise and synchronised.

    Args:
        FPT: a per-lead sequence of ``N x 13`` FPT tables (``FPT_Cell``); all share beat count.
        FPT_MultiChannel: the ``B x 13`` consensus table.
        samplerate: only consulted under ``set_fidelity("fixed")`` (B25's repair); ignored in the
            default ``"matlab"`` mode, where the factor is the hard-coded ``2.*``.

    Returns:
        ``(features_leadwise, features_sync)``:

        * ``features_leadwise`` -- ``L x B x 7``: P-wave duration, QRS duration, T-wave duration,
          PQ, PR, QT, RR.
        * ``features_sync`` -- ``B x 8``: the same six, then QTc (Framingham), then RR.
    """
    factor = _ms_per_sample(samplerate)

    fpt_cell = [np.asarray(t, dtype=np.float64) for t in FPT]
    fpt_mat = np.stack(fpt_cell, axis=2)  # `.m:50`: (N beats, 13 columns, L leads).
    multichannel = np.asarray(FPT_MultiChannel, dtype=np.float64)

    n_leads = len(fpt_cell)
    n_beats = fpt_mat.shape[0]

    # `.m:52-61`. Lead-wise, BEFORE the `< 5 -> NaN` mask. Each `FPT_mat(:,c,:)` is (N, L);
    # `.T` gives the (L, N) that MATLAB's `squeeze(...)'` produces.
    features_leadwise: F64 = np.zeros((n_leads, n_beats, 7), dtype=np.float64)
    features_leadwise[:, :, 0] = factor * (fpt_mat[:, 2, :] - fpt_mat[:, 0, :]).T  # P dur
    features_leadwise[:, :, 1] = factor * (fpt_mat[:, 7, :] - fpt_mat[:, 3, :]).T  # QRS dur
    features_leadwise[:, :, 2] = factor * (fpt_mat[:, 11, :] - fpt_mat[:, 9, :]).T  # T dur
    features_leadwise[:, :, 3] = factor * (fpt_mat[:, 3, :] - fpt_mat[:, 0, :]).T  # PQ
    features_leadwise[:, :, 4] = factor * (fpt_mat[:, 5, :] - fpt_mat[:, 0, :]).T  # PR
    features_leadwise[:, :, 5] = factor * (fpt_mat[:, 11, :] - fpt_mat[:, 3, :]).T  # QT
    features_leadwise[:, :, 6] = _rr_leadwise(fpt_mat, factor)  # RR

    # `.m:63`. Now drop unreliable annotations for the synchronised statistics.
    fpt_mat[fpt_mat < 5] = np.nan

    # `.m:65-86`. Synchronised: 2nd-latest offset minus 2nd-earliest onset across leads, so a
    # single mis-annotated lead cannot swing the result. `maxk`/`mink` put NaN last (compat).
    features_sync: F64 = np.zeros((n_beats, 8), dtype=np.float64)
    features_sync[:, 0] = _sync_span(fpt_mat, off=2, on=0, factor=factor)  # P dur
    features_sync[:, 1] = _sync_span(fpt_mat, off=7, on=3, factor=factor)  # QRS dur
    features_sync[:, 2] = _sync_span(fpt_mat, off=11, on=9, factor=factor)  # T dur
    features_sync[:, 3] = _sync_span(fpt_mat, off=3, on=0, factor=factor)  # PQ
    features_sync[:, 4] = _sync_span(fpt_mat, off=5, on=0, factor=factor)  # PR
    features_sync[:, 5] = _sync_span(fpt_mat, off=11, on=3, factor=factor)  # QT

    # `.m:83-86`. RR from the consensus table; last beat duplicated; QTc is Framingham.
    rr_multi = factor * np.diff(multichannel[:, 5])
    rr_multi = np.append(rr_multi, rr_multi[-1] if rr_multi.size else np.nan)
    features_sync[:, 6] = 1000.0 * (features_sync[:, 5] / 1000.0 + 0.154 * (1.0 - 0.001 * rr_multi))
    features_sync[:, 7] = rr_multi

    return features_leadwise, features_sync


def _rr_leadwise(fpt_mat: F64, factor: float) -> F64:
    """`.m:59-61`. Per-lead RR from column 6 (R peak), with the last beat duplicated."""
    rr = factor * np.diff(fpt_mat[:, 5, :], axis=0).T  # (L, N-1)
    last = rr[:, -1:] if rr.shape[1] else np.full((rr.shape[0], 1), np.nan)
    return np.concatenate([rr, last], axis=1)  # (L, N)


def _sync_span(fpt_mat: F64, *, off: int, on: int, factor: float) -> F64:
    """`.m:71-82`. 2nd-largest offset minus 2nd-smallest onset across leads, times the factor."""
    hi = maxk(fpt_mat[:, off, :], 2, axis=1)[:, 1]
    lo = mink(fpt_mat[:, on, :], 2, axis=1)[:, 1]
    return factor * (hi - lo)
