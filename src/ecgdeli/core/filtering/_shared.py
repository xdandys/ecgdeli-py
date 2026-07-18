"""Machinery common to the high-pass and low-pass ECG filters.

The two are near-duplicates: the same vector-orientation dance, filter-type dispatch,
ten-second edge-replicated extension, Nyquist clamp, and trailing isoline correction. Only
the filter itself differs; the shared scaffolding lives here.

One thing here is not scaffolding but a genuine trap: see :func:`zp2sos`.
"""

from __future__ import annotations

import numpy as np
import scipy.signal
from numpy.typing import ArrayLike

from ecgdeli.compat import F64, mround, wextend_sp0

#: MATLAB compares the raw ``varargin`` against each spelling; anything else is an error.
_CASE_SMOOTH = 1
_CASE_GAUSS = 2
_CASE_BUTTERWORTH = 3

_FILTER_TYPES: dict[str, int] = {
    "Smooth": _CASE_SMOOTH,
    "smooth": _CASE_SMOOTH,
    "s": _CASE_SMOOTH,
    "S": _CASE_SMOOTH,
    "Gauss": _CASE_GAUSS,
    "gauss": _CASE_GAUSS,
    "G": _CASE_GAUSS,
    "g": _CASE_GAUSS,
    "Butterworth": _CASE_BUTTERWORTH,
    "butterworth": _CASE_BUTTERWORTH,
    "B": _CASE_BUTTERWORTH,
    "b": _CASE_BUTTERWORTH,
}


def case_var(filter_type: str | None) -> int:
    """Resolve the filter-type string to MATLAB's ``case_var``. Default: Butterworth."""
    name = "Butterworth" if filter_type is None else filter_type
    try:
        return _FILTER_TYPES[name]
    except KeyError:
        raise ValueError("Filter type not recognized") from None


def as_columns(signal: ArrayLike) -> tuple[F64, bool]:
    """A *lying* vector is stood up, and remembered.

    MATLAB only does this for genuine vectors. A matrix is passed through untouched even
    if it is wider than it is tall -- so a 12-lead recording shorter than 12 samples would
    be filtered along the wrong axis, which is MATLAB's problem and now faithfully ours.
    """
    x = np.asarray(signal, dtype=np.float64)
    transposeflag = False
    if x.ndim == 1:
        x = x[:, None]
    elif x.ndim == 2 and 1 in x.shape and x.shape[1] > x.shape[0]:
        x = x.T
        transposeflag = True
    return np.ascontiguousarray(x), transposeflag


def extend(signal: F64, samplerate: float) -> tuple[F64, int]:
    """Replicate each edge by ten seconds.

    MATLAB extends right, then extends the *already-extended* vector left -- which for
    order-0 padding is just an edge clamp on both sides, ``l`` samples deep.
    """
    length = int(mround(samplerate * 10))
    padded: F64 = np.stack(
        [wextend_sp0(signal[:, i], length, "b") for i in range(signal.shape[1])], axis=1
    )
    return padded, length


def clamp_to_nyquist(frequency: float, samplerate: float) -> float:
    """MATLAB prints a warning; we stay silent and clamp."""
    if frequency > samplerate / 2:
        return float(np.floor(samplerate / 2 - 1))
    return frequency


def zp2sos(z: F64, p: F64, k: float) -> F64:
    """MATLAB ``zp2sos(z, p, k)``. **The pairing is not SciPy's default.** (Erratum E9.)

    SciPy's ``zpk2sos`` defaults to ``pairing='nearest'``, and for the 3rd-order Butterworth
    **low**-pass ECGdeli builds, that is not what MATLAB does. Both factor the same transfer
    function; they disagree on how to split it between the two sections:

    ===============  =============================  ===============================
    section          MATLAB ``zp2sos``              SciPy ``pairing='nearest'``
    ===============  =============================  ===============================
    real pole        one zero   ``b = [k, k, 0]``   two zeros  ``b = [k, 2k, k]``
    complex pair     two zeros  ``b = [1, 2, 1]``   one zero   ``b = [1, 1, 0]``
    ===============  =============================  ===============================

    ``pairing='keep_odd'`` reproduces MATLAB's split bit-exactly. The mismatch matters because
    ``filtfilt`` runs **per section** with a pad length from that section's own order (E7): the
    two pairings then differ on edge transients. Within this package the signal is edge-padded
    ten seconds before filtering, so the transient window is flat and both pairings converge --
    but the bug is latent here and lethal one call site away (a Butterworth filtfilt'd without
    that extension). We use ``keep_odd`` because it is right, not because this package can feel it.
    """
    sos: F64 = np.asarray(scipy.signal.zpk2sos(z, p, k, pairing="keep_odd"), dtype=np.float64)
    return sos


def butter_sos(order: int, frequency: float, samplerate: float, btype: str) -> F64:
    """``butter(order, 2*fc/samplerate, ...)`` then :func:`zp2sos`. MATLAB's Nyquist is 1."""
    z, p, k = scipy.signal.butter(order, 2 * frequency / samplerate, btype=btype, output="zpk")
    return zp2sos(np.asarray(z), np.asarray(p), float(k))
