"""Port of ECGdeli's ``ECG_Processing/`` (Stages 3-11)."""

from ecgdeli._matlab.processing.check_position_ecg_waves import Check_Position_ECG_Waves
from ecgdeli._matlab.processing.check_r_peaks_multi import Check_R_Peaks_Multi
from ecgdeli._matlab.processing.check_small_rr import Check_Small_RR
from ecgdeli._matlab.processing.l_operator import l_operator
from ecgdeli._matlab.processing.qrs_detection import QRS_Detection
from ecgdeli._matlab.processing.sync_r_peaks import Sync_R_Peaks

__all__ = [
    "Check_Position_ECG_Waves",
    "Check_R_Peaks_Multi",
    "Check_Small_RR",
    "QRS_Detection",
    "Sync_R_Peaks",
    "l_operator",
]
