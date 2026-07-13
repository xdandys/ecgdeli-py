"""Port of ``Filtering/ECG_High_Low_Filter.m``."""

from __future__ import annotations

from numpy.typing import ArrayLike

from ecgdeli._matlab.filtering.ecg_high_filter import ECG_High_Filter
from ecgdeli._matlab.filtering.ecg_low_filter import ECG_Low_Filter
from ecgdeli.compat import F64


def ECG_High_Low_Filter(
    signal: ArrayLike,
    samplerate: float,
    highpass_frequency: float,
    lowpass_frequency: float,
    filter_type: str | None = None,
) -> F64:
    """``ECG_High_Low_Filter.m:50``: high-pass, then low-pass. That is the entire function.

    Two consequences of it being a plain composition rather than a single band-pass design:

    * ``Isoline_Correction`` runs **twice** -- once at the tail of each sub-filter -- and
      the signal is extended and stripped twice. Neither is idempotent, so this is not the
      same as band-passing once and correcting once.
    * With ``filter_type='Smooth'`` the result is a *hybrid*: a Butterworth high-pass
      (B29 -- the high-pass has no smooth branch) followed by a genuinely smoothed
      low-pass. Nothing in the MATLAB says so.

    Despite what its help text claims, there is no notch or band-stop here.
    """
    filteredsignal = ECG_High_Filter(signal, samplerate, highpass_frequency, filter_type)
    filteredsignal = ECG_Low_Filter(filteredsignal, samplerate, lowpass_frequency, filter_type)
    return filteredsignal
