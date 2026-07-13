"""ecgdeli -- a faithful Python port of the KIT-IBT ECGdeli MATLAB toolbox.

The public API is 0-based and snake_case (PORTING-PLAN.md D3/D4). The
1:1 MATLAB transliteration lives in :mod:`ecgdeli._matlab`, stays 1-based, and
is never exposed directly.
"""

from ecgdeli._fidelity import Fidelity, get_fidelity, set_fidelity, strict_matlab

__version__ = "0.0.0"

__all__ = ["Fidelity", "__version__", "get_fidelity", "set_fidelity", "strict_matlab"]
