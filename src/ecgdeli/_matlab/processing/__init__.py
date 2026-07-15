"""Port of ECGdeli's ``ECG_Processing/`` (Stages 3-11)."""

from ecgdeli._matlab.processing.annotate_ecg_multi import Annotate_ECG_Multi
from ecgdeli._matlab.processing.check_position_ecg_waves import Check_Position_ECG_Waves
from ecgdeli._matlab.processing.check_r_peaks_multi import Check_R_Peaks_Multi
from ecgdeli._matlab.processing.check_small_rr import Check_Small_RR
from ecgdeli._matlab.processing.check_t_wave import Check_T_Wave
from ecgdeli._matlab.processing.create_template import Create_Template
from ecgdeli._matlab.processing.extract_amplitude_features_from_fpt import (
    ExtractAmplitudeFeaturesFromFPT,
)
from ecgdeli._matlab.processing.extract_interval_features_from_fpt import (
    ExtractIntervalFeaturesFromFPT,
)
from ecgdeli._matlab.processing.get_p_morphology import Get_P_Morphology
from ecgdeli._matlab.processing.l_operator import l_operator
from ecgdeli._matlab.processing.p_detection import P_Detection
from ecgdeli._matlab.processing.qrs_detection import QRS_Detection
from ecgdeli._matlab.processing.remove_pqrs import Remove_PQRS
from ecgdeli._matlab.processing.remove_qrs_single import Remove_QRS_single
from ecgdeli._matlab.processing.remove_qrst import Remove_QRST
from ecgdeli._matlab.processing.sync_beats import Sync_Beats
from ecgdeli._matlab.processing.sync_channels import Sync_Channels
from ecgdeli._matlab.processing.sync_r_peaks import Sync_R_Peaks
from ecgdeli._matlab.processing.t_detection import T_Detection

__all__ = [
    "Annotate_ECG_Multi",
    "Check_Position_ECG_Waves",
    "Check_R_Peaks_Multi",
    "Check_Small_RR",
    "Check_T_Wave",
    "Create_Template",
    "ExtractAmplitudeFeaturesFromFPT",
    "ExtractIntervalFeaturesFromFPT",
    "Get_P_Morphology",
    "P_Detection",
    "QRS_Detection",
    "Remove_PQRS",
    "Remove_QRST",
    "Remove_QRS_single",
    "Sync_Beats",
    "Sync_Channels",
    "Sync_R_Peaks",
    "T_Detection",
    "l_operator",
]
