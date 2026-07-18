"""Port of ``Filtering/ECG_High_Low_Filter.m``."""

from __future__ import annotations

from numpy.typing import ArrayLike

from ecgdeli.compat import F64
from ecgdeli.core.filtering.ecg_high_filter import ecg_high_filter
from ecgdeli.core.filtering.ecg_low_filter import ecg_low_filter


def ecg_high_low_filter(
    signal: ArrayLike,
    samplerate: float,
    highpass_frequency: float,
    lowpass_frequency: float,
    filter_type: str | None = None,
) -> F64:
    """High-pass, then low-pass. That is the entire function.

    Two consequences of it being a plain composition rather than a single band-pass design:

    * ``isoline_correction`` runs **twice** -- once at the tail of each sub-filter -- and
      the signal is extended and stripped twice. Neither is idempotent, so this is not the
      same as band-passing once and correcting once.
    * With ``filter_type='Smooth'`` the result is a *hybrid*: a Butterworth high-pass
      (B29 -- the high-pass has no smooth branch) followed by a genuinely smoothed
      low-pass. Nothing in the MATLAB says so.

    Despite what its help text claims, there is no notch or band-stop here.
    """
    filteredsignal = ecg_high_filter(signal, samplerate, highpass_frequency, filter_type)
    filteredsignal = ecg_low_filter(filteredsignal, samplerate, lowpass_frequency, filter_type)
    return filteredsignal
