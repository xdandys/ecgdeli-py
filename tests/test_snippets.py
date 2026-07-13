"""The committed Tier-1 regression net: 12 snippets, every native sample rate.

Today these only assert that the goldens are internally coherent -- there is no
Python implementation to compare against yet. From Stage 2 onward, each of these
becomes a parity assertion, and the FPT tables here are what a future session
diffs against when Stage 4 or Stage 7 regresses.

The point of the selection is **record diversity, not lead diversity**: fs
decides the wavelet level, the decimation ratio, and every rounding boundary in
the port, so a missing sample rate is a missing code path. Leads are cheap to
add back in Tier 2.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import GOLDEN_DIR, assert_fpt_equal

SNIPPETS = sorted(p.stem for p in (GOLDEN_DIR / "snippets").glob("*.npz"))

#: Every rate the corpus offers natively. If one of these ever disappears from
#: the snippet set, a whole branch of the port silently stops being covered.
REQUIRED_RATES = {250, 257, 360, 500, 1000}


def test_snippet_set_covers_every_native_sample_rate() -> None:
    rates = set()
    for name in SNIPPETS:
        with np.load(GOLDEN_DIR / "snippets" / f"{name}.npz", allow_pickle=False) as z:
            rates.add(int(z["fs"]))
    missing = REQUIRED_RATES - rates
    assert not missing, (
        f"no Tier-1 snippet at {sorted(missing)} Hz. fs selects the wavelet level and "
        "the decimate ratio -- a missing rate is a missing code path."
    )


def test_at_least_one_multilead_snippet() -> None:
    """Sync_Beats and FPT_MultiChannel are unreachable on a single lead."""
    multi = 0
    for name in SNIPPETS:
        with np.load(GOLDEN_DIR / "snippets" / f"{name}.npz", allow_pickle=False) as z:
            if z["signal"].shape[1] > 1:
                multi += 1
    assert multi >= 1, "no multi-lead snippet: the channel-sync path has no coverage"


@pytest.mark.parametrize("name", SNIPPETS)
def test_snippet_has_a_coherent_fpt_golden(golden, name: str) -> None:  # type: ignore[no-untyped-def]
    """Each snippet's MATLAB FPT is well-formed and consistent with its signal."""
    sig = golden(f"snippets/{name}")
    fpt = golden(f"snippets_fpt/{name}")

    assert not bool(fpt["threw"].ravel()[0]), f"{name} crashed in MATLAB"

    n_samples, n_leads = sig["signal"].shape
    assert int(fpt["fs"].ravel()[0]) == int(sig["fs"].ravel()[0])
    assert int(fpt["nleads"].ravel()[0]) == n_leads

    mc = fpt["FPT_MultiChannel"]
    assert mc.shape[1] == 13, "an FPT table has 13 columns"
    assert mc.shape[0] >= 3, f"{name}: only {mc.shape[0]} beats -- too thin to regress against"

    # Every R peak is a valid 1-based index into the signal. This is the assertion
    # that would catch a 0-based index leaking into the MATLAB-side goldens.
    r = mc[:, 5]
    assert (r >= 1).all() and (r <= n_samples).all(), f"{name}: R peaks outside the signal"
    assert (np.diff(r) > 0).all(), f"{name}: R peaks are not strictly increasing"

    # The per-lead tables must agree with FPT_MultiChannel on beat count -- that is
    # what Sync_Beats guarantees, and Stage 5's gate depends on it.
    for lead in range(n_leads):
        cell = fpt[f"FPT_Cell_{lead + 1:02d}"]
        assert cell.shape == mc.shape, f"{name}: FPT_Cell[{lead}] shape {cell.shape} != {mc.shape}"

    assert_fpt_equal(mc, mc)  # exercises the sentinel-aware comparator on real data
