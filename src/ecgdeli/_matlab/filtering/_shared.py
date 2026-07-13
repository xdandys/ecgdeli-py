"""Machinery common to ``ECG_High_Filter.m`` and ``ECG_Low_Filter.m``.

The two MATLAB files are near-duplicates: the same vector-orientation dance, the same
filter-type dispatch, the same ten-second edge-replicated extension, the same Nyquist
clamp, the same trailing ``Isoline_Correction``. Only the middle -- the filter itself --
genuinely differs. That shared scaffolding lives here so the two ports stay diffable
against their sources instead of against each other.

One thing in this module is not scaffolding but a genuine trap, and it is the single most
expensive line in Stage 2: see :func:`zp2sos`.
"""

from __future__ import annotations

import numpy as np
import scipy.signal
from numpy.typing import ArrayLike

from ecgdeli.compat import F64, mround, wextend_sp0

#: ``ECG_High_Filter.m:69-77`` / ``ECG_Low_Filter.m:70-78``. MATLAB compares the raw
#: ``varargin`` against each spelling; anything else is an error.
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
    """``ECG_High_Filter.m:53-62``: a *lying* vector is stood up, and remembered.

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
    """``ECG_High_Filter.m:87-95``: replicate each edge by ten seconds.

    MATLAB extends right, then extends the *already-extended* vector left -- which for
    order-0 padding is just an edge clamp on both sides, ``l`` samples deep.
    """
    length = int(mround(samplerate * 10))
    padded: F64 = np.stack(
        [wextend_sp0(signal[:, i], length, "b") for i in range(signal.shape[1])], axis=1
    )
    return padded, length


def clamp_to_nyquist(frequency: float, samplerate: float) -> float:
    """``ECG_High_Filter.m:98-101``. MATLAB prints a warning; we stay silent and clamp."""
    if frequency > samplerate / 2:
        return float(np.floor(samplerate / 2 - 1))
    return frequency


def zp2sos(z: F64, p: F64, k: float) -> F64:
    """MATLAB ``zp2sos(z, p, k)``. **The pairing is not SciPy's default.** (Erratum E9.)

    SciPy's ``zpk2sos`` defaults to ``pairing='nearest'``, and for the 3rd-order Butterworth
    **low**-pass ECGdeli builds, that is not what MATLAB does. Both factor the same transfer
    function; they disagree on *how to split it* between the two sections:

    ===============  =============================  ===============================
    section          MATLAB ``zp2sos``              SciPy ``pairing='nearest'``
    ===============  =============================  ===============================
    real pole        one zero   ``b = [k, k, 0]``   two zeros  ``b = [k, 2k, k]``
    complex pair     two zeros  ``b = [1, 2, 1]``   one zero   ``b = [1, 1, 0]``
    ===============  =============================  ===============================

    ``pairing='keep_odd'`` reproduces MATLAB's split to **2.2e-16** -- bit-exact -- at every
    sample rate. The high-pass comes out identical under either pairing, so checking only
    that one is how you conclude SciPy agrees with MATLAB and ship a differently-factored
    low-pass. PORTING-PLAN.md §2 asserted the two were identical "for every filter ECGdeli
    uses"; it was checked on the high-pass.

    **On how much this actually costs, be precise, because the intuitive answer is wrong.**
    The re-association would be harmless if the cascade were applied as a whole. It is not:
    ``filtfilt`` runs **per section**, and its pad length comes from that section's own order
    with trailing zeros stripped (Erratum E7), so SciPy's full-width first numerator takes
    ``padlen`` from 3 to 6. That changes the *edge transients* -- and nothing else.

    So the damage is entirely a function of what the signal's edges look like:

    * ``filtfilt`` on a **bare** signal -- max abs error **7.8e-05 to 3.6e-03** on the
      goldens' record, and up to **1.1e-01** on the longer ``compat/mfiltfilt`` fixture.
      Signal-dependent, and never less than four orders above the 1e-9 gate.
    * ``filtfilt`` inside ``ECG_Low_Filter`` -- max abs error **~1e-15**. Harmless.

    The difference is that every filter in this package first replicates each edge for **ten
    seconds** (``ECG_High_Filter.m:87-95``). The padded signal is flat where the transient
    would form, so a longer or shorter transient window makes no difference and the two
    pairings converge.

    Which means: within Stage 2, SciPy's default would have passed every golden. The bug is
    latent here and lethal one call site away -- any future stage that designs a Butterworth
    and filtfilts it without ECGdeli's extension. We use ``keep_odd`` because it is *right*,
    not because Stage 2 can feel it, and ``test_sos_matches_matlab_zp2sos`` pins the
    coefficients directly so the guarantee does not depend on an output that happens to mask
    them.
    """
    sos: F64 = np.asarray(scipy.signal.zpk2sos(z, p, k, pairing="keep_odd"), dtype=np.float64)
    return sos


def butter_sos(order: int, frequency: float, samplerate: float, btype: str) -> F64:
    """``butter(order, 2*fc/samplerate, ...)`` then :func:`zp2sos`. MATLAB's Nyquist is 1."""
    z, p, k = scipy.signal.butter(order, 2 * frequency / samplerate, btype=btype, output="zpk")
    return zp2sos(np.asarray(z), np.asarray(p), float(k))
