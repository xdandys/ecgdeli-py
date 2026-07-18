"""Port of ``Filtering/ECG_Low_Filter.m``."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli.compat import (
    F64,
    fspecial_gaussian,
    mconv_same,
    mfiltfilt_sos,
    mround,
    msmooth,
)
from ecgdeli.core.filtering._shared import (
    _CASE_BUTTERWORTH,
    _CASE_GAUSS,
    _CASE_SMOOTH,
    as_columns,
    butter_sos,
    case_var,
    clamp_to_nyquist,
    extend,
)
from ecgdeli.core.filtering.isoline_correction import isoline_correction


def ecg_low_filter(
    signal: ArrayLike,
    samplerate: float,
    lowpass_frequency: float,
    filter_type: str | None = None,
) -> F64:
    """Low-pass, then remove the constant offset.

    Unlike :func:`~ecgdeli.core.filtering.ecg_high_filter.ecg_high_filter`, this one has
    a real three-way ``switch`` -- all of ``'Butterworth'`` (default), ``'Gauss'`` and
    ``'Smooth'`` do something different. The asymmetry is what exposes B29 in the high-pass.
    """
    sig, transposeflag = as_columns(signal)
    case = case_var(filter_type)
    NCH = sig.shape[1]

    filteredsignal, extension_length = extend(sig, samplerate)
    lowpass_frequency = clamp_to_nyquist(lowpass_frequency, samplerate)

    if case == _CASE_SMOOTH:
        # Curve Fitting Toolbox `smooth`, not a plain moving average: an even span is
        # silently reduced by one, and the end windows shrink symmetrically rather than
        # being zero-padded. `compat.msmooth` carries both.
        nw = int(mround(samplerate / lowpass_frequency))
        for j in range(NCH):
            filteredsignal[:, j] = msmooth(filteredsignal[:, j], nw)
    elif case == _CASE_GAUSS:
        sigmaf = lowpass_frequency
        sigma = samplerate / (2 * np.pi * sigmaf)
        length_gauss = 2 * int(mround(4 * sigma)) + 1
        h = fspecial_gaussian((length_gauss, 1), sigma).ravel()
        for j in range(NCH):
            filteredsignal[:, j] = mconv_same(filteredsignal[:, j], h)
    elif case == _CASE_BUTTERWORTH:
        order = 3
        sos = butter_sos(order, lowpass_frequency, samplerate, "low")
        for j in range(NCH):
            filteredsignal[:, j] = mfiltfilt_sos(sos, filteredsignal[:, j])

    filteredsignal = filteredsignal[
        extension_length : filteredsignal.shape[0] - extension_length, :
    ]
    filteredsignal = isoline_correction(filteredsignal)[0]

    if transposeflag:
        filteredsignal = filteredsignal.T
    return filteredsignal
