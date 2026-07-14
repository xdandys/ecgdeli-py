"""Port of ``Filtering/ECG_Baseline_Removal.m``."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._matlab.filtering.isoline_correction import Isoline_Correction
from ecgdeli.compat import F64, mmedian, mpchip, mround


def ECG_Baseline_Removal(
    signal: ArrayLike, samplerate: float, window_length: float, overlap: float
) -> tuple[F64, F64]:
    """``ECG_Baseline_Removal.m:49``: estimate the wander by a sliding median, then subtract.

    ``window_length`` is in **seconds**; ``overlap`` is a fraction in ``[0, 1]``. Returns
    ``(filtered_signal, baseline)``. Both matter: the demo throws the filtered signal away
    and keeps only the baseline.

    The invariant worth knowing is that ``signal == filtered_signal + baseline`` holds
    exactly, because the trailing isoline offset is *added back* into the baseline rather
    than being allowed to vanish. That is what makes the two outputs a decomposition of the
    input rather than two loosely related signals.
    """
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim == 1:
        sig = sig[:, None]
    L, NCH = sig.shape

    # Seconds -> samples, then forced up to the next odd length so the window has a centre.
    wl = int(mround(window_length * samplerate))
    wl = wl + 1 - (wl % 2)
    window_half_length = (wl - 1) // 2

    if 0 <= overlap < 1:
        N = int(np.floor((L - wl * overlap) / (wl * (1 - overlap))))
        center = mround(wl * (1 - overlap) * np.arange(N)).astype(np.int64) + window_half_length + 1
    elif overlap == 1:
        # Degenerate but legal: a window centred on every single sample. The `pchip` below
        # then interpolates a curve through L points at L query points, i.e. does nothing.
        center = np.arange(1, L + 1, dtype=np.int64)
        N = L
    else:
        raise ValueError("overlap must be a number between 0 and 1")

    baseline: F64 = np.zeros(sig.shape, dtype=np.float64)
    filtered_signal: F64 = np.zeros(sig.shape, dtype=np.float64)

    for j in range(NCH):
        baseline_points = np.zeros(center.shape, dtype=np.float64)
        for i in range(N):
            leftInt = max(center[i] - window_half_length, 1)
            # `ECG_Baseline_Removal.m:81` clamps against `length(signal)`, which for a
            # matrix is max(size) -- the *number of samples* only because an ECG has more
            # samples than leads. A recording shorter than its lead count would clamp
            # against the lead count instead. Faithful, and inert for any real signal.
            rightInt = min(center[i] + window_half_length, max(L, NCH))
            baseline_points[i] = mmedian(sig[leftInt - 1 : rightInt, j])

        baseline[:, j] = mpchip(
            center.astype(np.float64),
            baseline_points,
            np.arange(1, L + 1, dtype=np.float64),
        )
        filtered_signal[:, j] = sig[:, j] - baseline[:, j]
        corrected, offset, _, _ = Isoline_Correction(filtered_signal[:, j])
        filtered_signal[:, j] = corrected.ravel()
        baseline[:, j] = baseline[:, j] + offset[0]

    return filtered_signal, baseline
