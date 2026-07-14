"""Port of ECGdeli's ``ECG_Processing/`` (Stages 3-11)."""

from ecgdeli._matlab.processing.check_position_ecg_waves import Check_Position_ECG_Waves
from ecgdeli._matlab.processing.check_small_rr import Check_Small_RR
from ecgdeli._matlab.processing.l_operator import l_operator
from ecgdeli._matlab.processing.sync_r_peaks import Sync_R_Peaks

__all__ = [
    "Check_Position_ECG_Waves",
    "Check_Small_RR",
    "Sync_R_Peaks",
    "l_operator",
]
