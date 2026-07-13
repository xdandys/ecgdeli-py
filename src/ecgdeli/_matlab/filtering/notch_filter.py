"""Port of ``Filtering/Notch_Filter.m``."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli.compat import F64, fspecial_gaussian, mround, wextend_sp0


def Notch_Filter(signal: ArrayLike, samplerate: float, f0: float, width: float) -> F64:
    """``Notch_Filter.m:45``: null out mains hum and its harmonics, in the frequency domain.

    Not an IIR notch -- this multiplies the FFT by a hand-built mask and transforms back.
    ``f0`` is the mains frequency, ``width`` its bandwidth in Hz. Every harmonic of ``f0``
    below Nyquist is notched.

    The mask is a Gaussian turned inside out: ``g = (max(g) - g) / (max(g) - min(g))`` maps
    the bell to **zero at the harmonic** rising to one at its tails, so multiplying by it
    removes energy rather than keeping it. Each notch is stamped twice -- once at bin ``b``
    and once at its conjugate partner ``L + 2 - b`` -- which is what keeps the inverse
    transform real; the ``real()`` at the end only mops up rounding.

    Channels are columns, and unlike the high/low filters there is no vector-orientation
    handling: a row vector is read as many one-sample channels.
    """
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim == 1:
        sig = sig[:, None]

    K = int(np.floor(samplerate / 2 * 1 / f0))  # harmonics below Nyquist

    extpoints = int(mround(0.5 * np.ceil(samplerate / width)))
    signal_extended: F64 = np.stack(
        [wextend_sp0(sig[:, i], extpoints, "b") for i in range(sig.shape[1])], axis=1
    )

    L = signal_extended.shape[0]
    f = np.arange(L, dtype=np.float64) / L * samplerate

    sigmaf = width
    sigma = float(np.ceil(L * sigmaf / samplerate))
    lg = 2 * int(mround(4 * sigma)) + 1
    lb = (lg - 1) // 2
    # The `[1, lg]` *row* form. The kernel is symmetric so the values match the column form
    # the compat golden pins, but this is the call site that actually needs the row.
    g = fspecial_gaussian((1, lg), sigma).ravel()
    g = 1.0 / (g.max() - g.min()) * (g.max() - g)

    H: F64 = np.ones(L, dtype=np.float64)
    for k in range(1, K + 1):
        # MATLAB's `[~, b] = min(abs(f - k*f0))` -- the nearest bin, first one on a tie.
        # Kept 1-based, because the conjugate index `L + 2 - b` is only correct in 1-based
        # arithmetic (bin 1 is DC and is its own partner).
        b = int(np.argmin(np.abs(f - k * f0))) + 1
        H[b - lb - 1 : b + lb] = g
        H[(L + 2 - b - lb) - 1 : (L + 2 - b + lb)] = g
        # No bounds clipping, deliberately: MATLAB has none either. A notch whose skirt
        # runs off the end of the spectrum -- a very low f0, or a very wide `width` -- is an
        # index error in MATLAB, and here the shape mismatch on the assignment raises too.
        # Clamping the slice instead would silently truncate the notch and filter *almost*
        # the right band, which is the worse failure.

    Y = H[:, None] * np.fft.fft(signal_extended, axis=0)
    Filtered_Signal: F64 = np.real(np.fft.ifft(Y, axis=0))
    return Filtered_Signal[extpoints : L - extpoints, :]
