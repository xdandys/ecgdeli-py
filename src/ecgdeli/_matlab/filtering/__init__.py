"""Port of ECGdeli's ``Filtering/`` (Stage 2).

Six functions, transliterated 1:1 from ``porting/original/Filtering/``. Channels are
columns throughout, and ``Isoline_Correction`` runs at the tail of nearly everything --
which is why its histogram is the most load-bearing primitive in the stage.

Two findings from the port are worth carrying in your head while reading this package:

* **E9** -- MATLAB's ``zp2sos`` and SciPy's ``zpk2sos`` pair the zeros of a 3rd-order
  Butterworth **low**-pass differently, which also changes ``filtfilt``'s per-section pad
  length. Inside these filters the ten-second edge extension absorbs it entirely (~1e-15),
  so it is *latent here*; on an unpadded signal the same two matrices differ by up to
  1e-01. Use ``keep_odd``, and see :func:`._shared.zp2sos` before calling ``filtfilt`` on
  anything that has not been extended.
* **B29** -- ``ECG_High_Filter``'s ``'Smooth'`` branch silently runs Butterworth. ECGdeli
  has no smooth high-pass. Replicated, not repaired.
"""

from ecgdeli._matlab.filtering.ecg_baseline_removal import ECG_Baseline_Removal
from ecgdeli._matlab.filtering.ecg_high_filter import ECG_High_Filter
from ecgdeli._matlab.filtering.ecg_high_low_filter import ECG_High_Low_Filter
from ecgdeli._matlab.filtering.ecg_low_filter import ECG_Low_Filter
from ecgdeli._matlab.filtering.isoline_correction import Isoline_Correction
from ecgdeli._matlab.filtering.notch_filter import Notch_Filter

__all__ = [
    "ECG_Baseline_Removal",
    "ECG_High_Filter",
    "ECG_High_Low_Filter",
    "ECG_Low_Filter",
    "Isoline_Correction",
    "Notch_Filter",
]
