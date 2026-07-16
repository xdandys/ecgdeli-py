"""Port of ``ECG_Processing/Check_R_Peaks_Multi.m``.

Re-delineates the QRS complexes of one lead against an FPT that already carries R peaks. The
QRS-peak-selection body is a verbatim copy of QRS_Detection's and lives in :mod:`._shared`;
what differs is everything around it:

* the pre-filter high-passes at 0.5 Hz and only adds a 250 Hz low-pass when ``fs > 500``,
  where QRS_Detection band-passes 0.5-30 Hz -- so ``I_ext`` sees a less smoothed signal;
* no decimation, wavelet or vote -- the R peaks are given;
* ``QRS_region`` comes straight off the caller's column 6, so there is no B4;
* no RR < 250 ms prune -- the returned table has as many rows as the input;
* ``donoff`` is 20 ms, not 25 (B26);
* it mutates the caller's table, writing columns 4-8 and leaving 1-3 and 9-13 intact.
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._matlab.filtering.ecg_high_filter import ECG_High_Filter
from ecgdeli._matlab.filtering.ecg_high_low_filter import ECG_High_Low_Filter
from ecgdeli._matlab.processing._shared import select_qrs_peaks
from ecgdeli.compat import F64, mround

_N_COLUMNS = 13


def Check_R_Peaks_Multi(
    signal: ArrayLike,
    samplerate: float,
    FPT: ArrayLike,
    *varargin: float,
) -> F64:
    """Recheck the exact position of the R peaks.

    Args:
        signal: a single-lead ECG, 1-D.
        samplerate: Hz.
        FPT: the caller's 1-based N x 13 table. Column 6 supplies the R peaks; columns 1-3
            and 9-13 are passed through untouched.
        *varargin: the width of the search vicinity in SECONDS. ``WB`` is
            ``ceil(varargin[0]*fs/2)`` -- the argument is a FULL width and gets halved.
            Defaults to a ``WB`` of ``ceil(50e-3*fs)``. Nothing in ECGdeli passes it.

    Returns:
        The FPT with columns 4-8 rewritten. ``(0, 13)`` when the input carries fewer than
        three beats.

    Raises:
        MatlabIndexError: when a beat's +-WB template window runs off either edge of the
            signal (B33: this function clamps neither end, and takes a caller-supplied FPT).
    """
    sig = np.asarray(signal, dtype=np.float64).ravel()
    fpt: F64 = np.asarray(FPT, dtype=np.float64)
    if fpt.ndim == 1:
        fpt = fpt[None, :]
    fpt = fpt.copy()

    # High-pass only below 500 Hz; band-pass 0.5-250 Hz above it.
    if samplerate > 500:
        sig = ECG_High_Low_Filter(sig, samplerate, 0.5, 250, "B").ravel()
    else:
        sig = ECG_High_Filter(sig, samplerate, 0.5, "B").ravel()

    # The <3-beat guard fires BEFORE anything is built -- unlike QRS_Detection's, which sits
    # after QRS_region and FPT have been allocated.
    R_Synced: F64 = fpt[:, 5]
    if R_Synced.size < 3:
        warnings.warn(
            "Too little QRS complexes were detected. Returning an empty FPT table",
            UserWarning,
            stacklevel=2,
        )
        return np.zeros((0, _N_COLUMNS))

    # `ceil`, where QRS_Detection uses `round`. They diverge only when `fs mod 20` lands in
    # 1..9 -- a real difference in the source with no observable consequence. Transliterated.
    if not varargin:
        WB = int(np.ceil(50e-3 * samplerate))
    else:
        WB = int(np.ceil(varargin[0] * samplerate / 2))

    # Straight off the caller's column 6, no trim and no bounds check, so `QRS_region` and
    # `R_Synced` always agree in length. No B4.
    QRS_region: F64 = np.column_stack([R_Synced - WB, R_Synced + WB])

    # PARITY(B26): 20 ms here, 25 ms in QRS_Detection. This file agrees with its own comment,
    # so QRS_Detection carries the `fixed` branch and this one does not.
    donoff = int(mround(20e-3 * samplerate))

    QRSon, QPOS, RPOS, SPOS, QRSoff = select_qrs_peaks(sig, R_Synced, QRS_region, WB, donoff)

    # Columns 4-8 only. Everything else the caller supplied survives.
    fpt[:, 3] = QRSon
    fpt[:, 4] = QPOS
    fpt[:, 5] = RPOS
    fpt[:, 6] = SPOS
    fpt[:, 7] = QRSoff
    return fpt
