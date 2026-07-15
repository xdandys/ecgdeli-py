"""ecgdeli -- a faithful Python port of the KIT-IBT ECGdeli MATLAB toolbox.

The public API is 0-based and snake_case (PORTING-PLAN.md D3/D4). The
1:1 MATLAB transliteration lives in :mod:`ecgdeli._matlab`, stays 1-based, and
is never exposed directly.

Typical use -- filter, annotate, read fiducials (all 0-based)::

    import ecgdeli

    filtered = ecgdeli.filter_ecg(signal, fs)      # samples x leads
    ann = ecgdeli.annotate(filtered, fs)

    lead = ann.leads[0]
    r_peaks = lead.r_peak                            # 0-based; index the signal directly
    amps = lead.amplitudes(filtered[:, 0])           # NaN where a beat's fiducial is missing
    print(ann.intervals().qt)                        # consensus QT per beat, in ms

Bug-for-bug MATLAB behaviour is the default; opt into documented fixes with
``ecgdeli.set_fidelity("fixed")``.
"""

from ecgdeli._errors import MatlabError, MatlabIndexError, MatlabUndefinedError
from ecgdeli._fidelity import Fidelity, fidelity, get_fidelity, set_fidelity, strict_matlab
from ecgdeli.api import (
    Annotation,
    PMorphology,
    PShape,
    Waves,
    annotate,
    bandpass_filter,
    correct_isoline,
    filter_ecg,
    notch_filter,
    p_morphology,
    remove_baseline,
)
from ecgdeli.fpt import FPT, FPT_COLUMNS, MISSING, CellState, Intervals, Wave

__version__ = "0.0.0"

__all__ = [
    "FPT",
    "FPT_COLUMNS",
    "MISSING",
    "Annotation",
    "CellState",
    "Fidelity",
    "Intervals",
    "MatlabError",
    "MatlabIndexError",
    "MatlabUndefinedError",
    "PMorphology",
    "PShape",
    "Wave",
    "Waves",
    "__version__",
    "annotate",
    "bandpass_filter",
    "correct_isoline",
    "fidelity",
    "filter_ecg",
    "get_fidelity",
    "notch_filter",
    "p_morphology",
    "remove_baseline",
    "set_fidelity",
    "strict_matlab",
]
