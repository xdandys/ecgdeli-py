"""Port of ECGdeli's ``Filtering/`` (Stage 2).

Six functions, transliterated 1:1 from ``porting/original/Filtering/``. Channels are
columns throughout, and ``isoline_correction`` runs at the tail of nearly everything --
which is why its histogram is the most load-bearing primitive in the stage.

Two findings from the port are worth carrying in your head while reading this package:

* **E9** -- MATLAB's ``zp2sos`` and SciPy's ``zpk2sos`` pair the zeros of a 3rd-order
  Butterworth **low**-pass differently, which also changes ``filtfilt``'s per-section pad
  length. Inside these filters the ten-second edge extension absorbs it entirely (~1e-15),
  so it is *latent here*; on an unpadded signal the same two matrices differ by up to
  1e-01. Use ``keep_odd``, and see :func:`._shared.zp2sos` before calling ``filtfilt`` on
  anything that has not been extended.
* **B29** -- ``ecg_high_filter``'s ``'Smooth'`` branch silently runs Butterworth. ECGdeli
  has no smooth high-pass. Replicated, not repaired.
"""

from ecgdeli.core.filtering.ecg_baseline_removal import ecg_baseline_removal
from ecgdeli.core.filtering.ecg_high_filter import ecg_high_filter
from ecgdeli.core.filtering.ecg_high_low_filter import ecg_high_low_filter
from ecgdeli.core.filtering.ecg_low_filter import ecg_low_filter
from ecgdeli.core.filtering.isoline_correction import isoline_correction
from ecgdeli.core.filtering.notch_filter import notch_filter

__all__ = [
    "ecg_baseline_removal",
    "ecg_high_filter",
    "ecg_high_low_filter",
    "ecg_low_filter",
    "isoline_correction",
    "notch_filter",
]
