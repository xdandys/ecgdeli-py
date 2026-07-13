"""Port of ``Filtering/Isoline_Correction.m``.

Subtract each channel's most frequent amplitude. The whole function is four lines of
MATLAB, and every one of them is a place the naive translation goes wrong -- which is why
it is worth its own module rather than being inlined into the filters that all end with it.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli.compat import F64, mhist


def Isoline_Correction(
    signal: ArrayLike, number_bins: int | None = None
) -> tuple[F64, F64, F64, F64]:
    """``Isoline_Correction.m:52``: remove each channel's modal amplitude.

    Returns MATLAB's four outputs -- ``(filteredsignal, offset, frequency_matrix,
    bins_matrix)``. The last two are the histogram itself; the golden harness dumps them,
    because when an isoline offset comes out wrong they are the only way to see *why*.

    Three traps, in the order they bite:

    * The histogram is MATLAB's legacy ``hist``, not ``np.histogram`` -- right-closed bins,
      and edges built before centres. :func:`ecgdeli.compat.mhist` carries the detail; the
      short version is that on quantised ADC samples the two constructions disagree about
      thousands of samples and can move the mode.
    * ``max`` returns the **first** maximum, so a tie between two equally-populated bins
      resolves to the *lower* amplitude. ``np.argmax`` agrees, but only by coincidence of
      convention -- it is load-bearing, not incidental.
    * The offset is a bin **centre**, never a sample value. The corrected signal therefore
      does not generally contain a zero.

    Channels are columns. There is no vector-orientation handling here (unlike the two
    filters), so a row vector is read as many one-sample channels -- MATLAB's behaviour,
    preserved.
    """
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim == 1:
        sig = sig[:, None]

    number_channels = sig.shape[1]
    if number_bins is None:
        number_bins = min(2**10, sig.shape[0])

    filteredsignal: F64 = np.zeros(sig.shape, dtype=np.float64)
    frequency_matrix: F64 = np.zeros((number_bins, number_channels), dtype=np.float64)
    bins_matrix: F64 = np.zeros((number_bins, number_channels), dtype=np.float64)
    offset: F64 = np.zeros(number_channels, dtype=np.float64)

    for i in range(number_channels):
        frequency, bins = mhist(sig[:, i], number_bins)
        frequency_matrix[:, i] = frequency
        bins_matrix[:, i] = bins
        pos = int(np.argmax(frequency))
        offset[i] = bins[pos]
        filteredsignal[:, i] = sig[:, i] - offset[i]

    return filteredsignal, offset, frequency_matrix, bins_matrix
