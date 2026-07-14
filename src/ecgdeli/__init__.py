"""ecgdeli -- a faithful Python port of the KIT-IBT ECGdeli MATLAB toolbox.

The public API is 0-based and snake_case (PORTING-PLAN.md D3/D4). The
1:1 MATLAB transliteration lives in :mod:`ecgdeli._matlab`, stays 1-based, and
is never exposed directly.
"""

from ecgdeli._errors import MatlabError, MatlabIndexError, MatlabUndefinedError
from ecgdeli._fidelity import Fidelity, fidelity, get_fidelity, set_fidelity, strict_matlab
from ecgdeli.fpt import FPT, FPT_COLUMNS, MISSING, CellState, Intervals, Wave

__version__ = "0.0.0"

__all__ = [
    "FPT",
    "FPT_COLUMNS",
    "MISSING",
    "CellState",
    "Fidelity",
    "Intervals",
    "MatlabError",
    "MatlabIndexError",
    "MatlabUndefinedError",
    "Wave",
    "__version__",
    "fidelity",
    "get_fidelity",
    "set_fidelity",
    "strict_matlab",
]
