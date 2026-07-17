"""The regression net's record diversity -- one guard, over the surviving oracle set.

``fs`` decides the wavelet level, the decimation ratio, and every rounding boundary in the
port, so a missing sample rate is a missing code path. The old Tier-1 "snippet" goldens existed
to pin that before a Python implementation existed to compare against; now ``test_regression.py``
runs the real pipeline on the committed oracle records, and this only has to guarantee those
records still span every native rate (and stay multi-lead, so the channel-sync path is reached).
"""

from __future__ import annotations

import numpy as np

from tests._synth import _ORACLE

#: Every rate the corpus offers natively. If one disappears from the oracle set, a whole branch
#: of the port silently stops being covered.
REQUIRED_RATES = {250, 257, 360, 500, 1000}


def _oracle_records() -> list[tuple[int, int]]:
    out = []
    for d in sorted(_ORACLE.glob("*/")):
        with np.load(d / "matlab.npz", allow_pickle=False) as z:
            out.append((int(z["fs"]), int(z["signal"].shape[1])))
    return out


def test_oracle_set_covers_every_native_sample_rate() -> None:
    rates = {fs for fs, _ in _oracle_records()}
    missing = REQUIRED_RATES - rates
    assert not missing, (
        f"no oracle record at {sorted(missing)} Hz. fs selects the wavelet level and the "
        "decimate ratio -- a missing rate is a missing code path."
    )


def test_oracle_set_has_a_multilead_record() -> None:
    """Sync_Beats and FPT_MultiChannel are unreachable on a single lead."""
    assert any(n_leads > 1 for _, n_leads in _oracle_records()), (
        "no multi-lead oracle record: the channel-sync path has no coverage"
    )
