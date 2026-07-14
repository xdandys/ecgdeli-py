"""Port of ``ECG_Processing/Check_R_Peaks_Multi.m``.

Re-delineates the QRS complexes of one lead against an FPT that already carries R peaks --
after a channel sync, after re-filtering, or when the R peaks came from somewhere else
entirely (a labelled database, another toolbox). Its one call site is
``Annotate_ECG_Multi.m:100``, the ``fpt_flag`` path.

``:106-257`` is a verbatim copy of ``QRS_Detection.m:297-448``; it lives in :mod:`._shared`.
What differs is everything *around* it:

* **the pre-filter.** ``QRS_Detection`` always band-passes 0.5-30 Hz. This one high-passes
  at 0.5 Hz and only adds a low-pass -- at **250 Hz** -- when ``fs > 500``. So ``I_ext`` is
  computed on a far less smoothed signal, and that, not the shared code, is the biggest
  behavioural difference between the two functions;
* **no decimation, no wavelet, no vote** -- the R peaks are given;
* **``QRS_region`` comes straight off the caller's ``FPT(:,6)``**, so there is no B4;
* **no RR < 250 ms prune** -- it never removes a beat, and the returned table has exactly as
  many rows as the input;
* **``donoff`` is 20 ms, not 25** (B26);
* it **mutates the caller's table**, writing columns 4-8 and leaving 1-3 and 9-13 intact --
  so a PQRST FPT keeps its P and T columns. ``QRS_Detection`` returns a fresh zeros table.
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
    """``Check_R_Peaks_Multi.m:49``: recheck the exact position of the R peaks.

    Args:
        signal: a single-lead ECG, 1-D.
        samplerate: Hz.
        FPT: the caller's **1-based** N x 13 table. Column 6 supplies the R peaks; columns
            1-3 and 9-13 are passed through untouched.
        *varargin: the width of the search vicinity in **seconds**. ``WB`` is
            ``ceil(varargin[0]*fs/2)``, i.e. the argument is a *full* width and gets halved.
            Defaulted to a ``WB`` of ``ceil(50e-3*fs)`` -- equivalent to passing 0.1, though
            the help text at ``:35`` claims the default vicinity is 0.09 s. Nothing in
            ECGdeli passes it.

    Returns:
        The FPT with columns 4-8 rewritten. ``(0, 13)`` for MATLAB's ``[]`` when the input
        carries fewer than three beats.

    Raises:
        MatlabIndexError: when a beat's +-WB template window runs off either edge of the
            signal. That is B33: this function clamps neither end, and it takes a
            caller-supplied FPT, so it is genuinely reachable.
    """
    sig = np.asarray(signal, dtype=np.float64).ravel()
    fpt: F64 = np.asarray(FPT, dtype=np.float64)
    if fpt.ndim == 1:
        fpt = fpt[None, :]
    fpt = fpt.copy()

    # `:71-80`. High-pass only below 500 Hz; band-pass 0.5-250 Hz above it. The comment
    # again says "Highpass 5Hz" where the code says 0.5.
    if samplerate > 500:
        sig = ECG_High_Low_Filter(sig, samplerate, 0.5, 250, "B").ravel()
    else:
        sig = ECG_High_Filter(sig, samplerate, 0.5, "B").ravel()

    # `:83-93`. The <3-beat guard fires BEFORE anything is built -- unlike QRS_Detection's,
    # which sits after QRS_region and FPT have been allocated.
    R_Synced: F64 = fpt[:, 5]
    if R_Synced.size < 3:
        warnings.warn(
            "Too little QRS complexes were detected. Returning an empty FPT table",
            UserWarning,
            stacklevel=2,
        )
        return np.zeros((0, _N_COLUMNS))

    # `:97-101`. `ceil`, where QRS_Detection uses `round`. The two agree at every rate in
    # the corpus (both give 13/13/18/25/50 at 250/257/360/500/1000) and diverge only when
    # `fs mod 20` lands in 1..9 -- so this is a real difference in the source with no
    # observable consequence on any record we have. Transliterated, not unified.
    if not varargin:
        WB = int(np.ceil(50e-3 * samplerate))
    else:
        WB = int(np.ceil(varargin[0] * samplerate / 2))

    # `:102-103`. Straight off the caller's column 6, with no trim and no bounds check --
    # so `QRS_region` and `R_Synced` always agree in length here. No B4.
    QRS_region: F64 = np.column_stack([R_Synced - WB, R_Synced + WB])

    # PARITY(B26): 20 ms here, 25 ms in QRS_Detection.m:428. Both comments say 20 ms, so
    # this file is the one that agrees with its own documentation -- which is why it is
    # QRS_Detection that carries the `fixed` branch and this one does not.
    donoff = int(mround(20e-3 * samplerate))

    QRSon, QPOS, RPOS, SPOS, QRSoff = select_qrs_peaks(sig, R_Synced, QRS_region, WB, donoff)

    # `:259-264`. Columns 4-8 only. Everything else the caller supplied survives.
    fpt[:, 3] = QRSon
    fpt[:, 4] = QPOS
    fpt[:, 5] = RPOS
    fpt[:, 6] = SPOS
    fpt[:, 7] = QRSoff
    return fpt
