"""Port of ``Filtering/ECG_High_Filter.m``."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._matlab.filtering._shared import (
    _CASE_BUTTERWORTH,
    _CASE_GAUSS,
    _CASE_SMOOTH,
    as_columns,
    butter_sos,
    case_var,
    clamp_to_nyquist,
    extend,
)
from ecgdeli._matlab.filtering.isoline_correction import Isoline_Correction
from ecgdeli.compat import F64, fspecial_gaussian, mconv_same, mfiltfilt_sos, mround


def ECG_High_Filter(
    signal: ArrayLike,
    samplerate: float,
    highpass_frequency: float,
    filter_type: str | None = None,
) -> F64:
    """``ECG_High_Filter.m:48``: high-pass, then remove the constant offset.

    ``filter_type`` is ``'Butterworth'`` (default), ``'Gauss'`` or ``'Smooth'``, in any of
    MATLAB's accepted spellings -- but see B29 below: only *two* of those three do anything
    distinct.
    """
    sig, transposeflag = as_columns(signal)
    case = case_var(filter_type)
    NCH = sig.shape[1]

    filteredsignal, extension_length = extend(sig, samplerate)
    highpass_frequency = clamp_to_nyquist(highpass_frequency, samplerate)

    # PARITY(B29): `ECG_High_Filter.m:105` guards this branch with
    # `if case_var==1 || case_var==3` -- case 1 being *Smooth* and case 3 *Butterworth*.
    # So asking for the Smooth high-pass silently gets you a Butterworth one. ECGdeli has
    # no smooth high-pass at all; the dispatch above accepts the word and then ignores it.
    # Verified against the goldens: max|hp_S - hp_B| == 0.0 at every sample rate. Its
    # sibling `ECG_Low_Filter` has a real three-way switch, which is what makes this look
    # like an omission rather than a design.
    #
    # Replicated, not repaired: there is no ground truth for what a smooth high-pass in
    # ECGdeli *should* be, so inventing one would put the stage's only untestable branch in
    # its hottest path. `fixed` mode is deliberately identical here (PARITY.md B29).
    if case in (_CASE_SMOOTH, _CASE_BUTTERWORTH):
        order = 3
        sos = butter_sos(order, highpass_frequency, samplerate, "high")
        for j in range(NCH):
            filteredsignal[:, j] = mfiltfilt_sos(sos, filteredsignal[:, j])
    elif case == _CASE_GAUSS:
        # A Gaussian high-pass is a delta minus a Gaussian low-pass: negate the kernel and
        # add 1 to its centre tap. `length_gauss` is odd by construction, so `mconv_same`'s
        # even-kernel offset trap never fires here -- it does in P_Detection.
        sigmaf = highpass_frequency
        sigma = samplerate / (2 * np.pi * sigmaf)
        length_gauss = 2 * int(mround(4 * sigma)) + 1
        h = -fspecial_gaussian((length_gauss, 1), sigma).ravel()
        h[(length_gauss + 1) // 2 - 1] += 1.0
        for j in range(NCH):
            filteredsignal[:, j] = mconv_same(filteredsignal[:, j], h)

    filteredsignal = filteredsignal[
        extension_length : filteredsignal.shape[0] - extension_length, :
    ]
    filteredsignal = Isoline_Correction(filteredsignal)[0]

    if transposeflag:
        filteredsignal = filteredsignal.T
    return filteredsignal
