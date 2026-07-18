"""Port of ECGdeli's ``ECG_Processing/`` (Stages 3-11)."""

from ecgdeli.core.processing.annotate_ecg_multi import annotate_multi
from ecgdeli.core.processing.check_position_ecg_waves import check_wave_positions
from ecgdeli.core.processing.check_r_peaks_multi import check_r_peaks
from ecgdeli.core.processing.check_small_rr import check_small_rr
from ecgdeli.core.processing.check_t_wave import check_t_wave
from ecgdeli.core.processing.create_template import create_template
from ecgdeli.core.processing.extract_amplitude_features_from_fpt import (
    extract_amplitude_features,
)
from ecgdeli.core.processing.extract_interval_features_from_fpt import (
    extract_interval_features,
)
from ecgdeli.core.processing.get_p_morphology import p_morphology_core
from ecgdeli.core.processing.l_operator import l_operator
from ecgdeli.core.processing.p_detection import detect_p
from ecgdeli.core.processing.qrs_detection import detect_qrs
from ecgdeli.core.processing.remove_pqrs import remove_pqrs
from ecgdeli.core.processing.remove_qrs_single import remove_qrs_single
from ecgdeli.core.processing.remove_qrst import remove_qrst
from ecgdeli.core.processing.sync_beats import sync_beats
from ecgdeli.core.processing.sync_channels import sync_channels
from ecgdeli.core.processing.sync_r_peaks import sync_r_peaks
from ecgdeli.core.processing.t_detection import detect_t

__all__ = [
    "annotate_multi",
    "check_r_peaks",
    "check_small_rr",
    "check_t_wave",
    "check_wave_positions",
    "create_template",
    "detect_p",
    "detect_qrs",
    "detect_t",
    "extract_amplitude_features",
    "extract_interval_features",
    "l_operator",
    "p_morphology_core",
    "remove_pqrs",
    "remove_qrs_single",
    "remove_qrst",
    "sync_beats",
    "sync_channels",
    "sync_r_peaks",
]
