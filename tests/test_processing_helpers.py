"""The four Stage-3 helpers: ``l_operator``, ``Check_Position_ECG_Waves``, ``Check_Small_RR``,
``Sync_R_Peaks``.

End-to-end parity (these all run inside ``Annotate_ECG_Multi``) is covered by
``test_regression.py``. What is left here is the branch behaviour the oracle's records do not
isolate -- B6's inverted roughness comparison, the ``RR <= 250`` boundary, the single-channel
short-RR asymmetry, and B3's missing empty-guard -- each on a hand-built FPT whose geometry
triggers exactly the path under test.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from ecgdeli._errors import MatlabIndexError
from ecgdeli._fidelity import fidelity
from ecgdeli._matlab.processing import (
    Check_Position_ECG_Waves,
    Check_Small_RR,
    Sync_R_Peaks,
    l_operator,
)

# FPT columns are 1-based in MATLAB; 0-based here: P peak = 1, R peak = 5, T peak = 10.
_P_PEAK, _R_PEAK, _T_PEAK = 1, 5, 10


def _fpt(**cols: list[float]) -> npt.NDArray[np.float64]:
    """An FPT with the named 0-based columns set (e.g. ``_fpt(_5=[1000, 1800])`` for R peaks)."""
    n = len(next(iter(cols.values())))
    fpt = np.zeros((n, 13), dtype=np.float64)
    for key, vals in cols.items():
        fpt[:, int(key.lstrip("_"))] = vals
    return fpt


# ---------------------------------------------------------------- l_operator


def test_l_operator_is_a_normalised_similarity() -> None:
    """Identical leads score 1; a pure scaling is still perfectly similar in ``non_centered``;
    and the value is bounded. These pin the arithmetic without a real-record golden.
    """
    assert l_operator(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0, 4.0])) == 1.0
    assert l_operator(np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0, 4.0, 6.0, 8.0])) == 0.8


def test_l_operator_degenerate_all_zero_is_one() -> None:
    """`:87` -- two dead leads are "identical", not 0/0. And centering can CREATE this case."""
    assert l_operator(np.zeros(5), np.zeros(5)) == 1.0
    assert l_operator(np.ones(5), np.ones(5), "centered") == 1.0


def test_l_operator_error_paths() -> None:
    """MATLAB's three error paths, reproduced as clean Python exceptions."""
    with pytest.raises(ValueError, match="same length"):
        l_operator([1, 2, 3], [1, 2])
    with pytest.raises(ValueError, match="'centered' or 'non_centered'"):
        l_operator([1, 2], [1, 2], "nonsense")
    with pytest.raises(ValueError, match="standing vector"):
        l_operator(np.ones((3, 2)), np.ones((3, 2)))
    with pytest.raises(ValueError, match="standing vector"):
        l_operator([], [])


# ---------------------------------------------------- Check_Position_ECG_Waves


def test_check_position_drops_beats_whose_peaks_are_out_of_order() -> None:
    """The expected order is P < R < T within a beat, and beat i's last peak before beat
    i+1's first. Only the peaks (columns 2/6/11) are checked; at least two must be present.
    """
    # Within-beat disorder: beat 2's P peak sits after its R peak.
    within = _fpt(_1=[900, 2500, 2900], _5=[1000, 2000, 3000])
    _chk, removed = Check_Position_ECG_Waves(within)
    np.testing.assert_array_equal(removed, [2])  # 1-based, callers index other tables with it

    # Between-beat disorder: beat 1's R peak sits after beat 2's P peak.
    between = _fpt(_1=[900, 1900, 2900], _5=[2500, 2000, 3000])
    _chk, removed = Check_Position_ECG_Waves(between)
    np.testing.assert_array_equal(removed, [1])


def test_check_position_handles_degenerate_shapes() -> None:
    """A 1-D row is promoted to ``(1, 13)``, an empty table returns empty, and a single beat
    has no successor to compare against (the between-beat branch is skipped).
    """
    row = np.zeros(13)
    row[[_P_PEAK, _R_PEAK]] = [900, 1000]
    chk, removed = Check_Position_ECG_Waves(row)
    assert chk.shape == (1, 13) and removed.size == 0

    chk, removed = Check_Position_ECG_Waves(np.zeros((0, 13)))
    assert chk.shape[0] == 0 and removed.size == 0


def test_a_qrs_only_table_is_never_checked() -> None:
    """`:54` -- with fewer than two peak columns present, the whole body is skipped, so a
    QRS-only table (only the R column populated) removes nothing however disordered it is.
    Sync_Beats relies on this.
    """
    qrs_only = _fpt(_5=[3000, 1000, 2000, 4000])  # R out of order, but it is the only peak
    checked, removed = Check_Position_ECG_Waves(qrs_only)
    assert removed.size == 0
    np.testing.assert_array_equal(checked, qrs_only)


# ---------------------------------------------------------------- Check_Small_RR


def test_b6_the_roughness_comparison_is_inverted() -> None:
    """B6, demonstrated rather than asserted -- and the strict/fixed pair.

    A spurious detection at 2700 sits 100 ms after the true beat at 2600, in an otherwise
    perfect 800 ms rhythm. Dropping the spurious beat restores that rhythm exactly. MATLAB
    drops the TRUE one; ``fixed`` drops the artefact.
    """
    fpt_in = _fpt(_5=[1000, 1800, 2600, 2700, 3400, 4200])

    with fidelity("matlab"):
        strict, strict_removed = Check_Small_RR(fpt_in.copy(), 1000.0)
    with fidelity("fixed"):
        fixed, fixed_removed = Check_Small_RR(fpt_in.copy(), 1000.0)

    # MATLAB keeps the artefact at 2700 and deletes the real beat at 2600...
    np.testing.assert_array_equal(strict_removed, [3])
    assert 2600.0 not in strict[:, 5] and 2700.0 in strict[:, 5]

    def roughness(r: npt.NDArray[np.float64]) -> float:
        return float(np.sum(np.abs(np.diff(np.diff(r)))))

    # ...leaving a rhythm measurably more ragged than the one it threw away.
    assert roughness(fixed[:, 5]) < roughness(strict[:, 5])
    assert roughness(fixed[:, 5]) == 0.0, "dropping the artefact restores a perfect rhythm"

    # `fixed` drops the artefact instead. Both arms of the `if` are covered.
    np.testing.assert_array_equal(fixed_removed, [4])
    assert 2600.0 in fixed[:, 5] and 2700.0 not in fixed[:, 5]


def test_check_small_rr_boundary_is_inclusive() -> None:
    """`:48` is ``RR <= 250``: 250 ms is removed, 251 ms is kept, one sample across the edge."""
    at_250 = _fpt(_5=[1000, 1250, 2050])  # a 250 ms interval, then a normal one
    over_250 = _fpt(_5=[1000, 1251, 2051])
    assert Check_Small_RR(at_250, 1000.0)[1].size == 1, "250 ms is removed"
    assert Check_Small_RR(over_250, 1000.0)[1].size == 0, "251 ms is kept"


def test_check_small_rr_leaves_a_clean_rhythm_untouched() -> None:
    """No sub-250 ms interval means the ``while`` loop never runs and nothing is removed."""
    clean = _fpt(_5=[1000, 1800, 2600, 3400, 4200])
    got, removed = Check_Small_RR(clean, 1000.0)
    assert removed.size == 0
    np.testing.assert_array_equal(got, clean)


def test_check_small_rr_handles_degenerate_shapes() -> None:
    """A 1-D row is promoted, an empty table returns empty, and a single-beat table has no RR
    to test.
    """
    row = np.zeros(13)
    row[_R_PEAK] = 1000
    got, removed = Check_Small_RR(row, 1000.0)
    assert got.shape == (1, 13) and removed.size == 0

    got, removed = Check_Small_RR(np.zeros((0, 13)), 1000.0)
    assert got.shape[0] == 0 and removed.size == 0


# ---------------------------------------------------------------- Sync_R_Peaks


def _leads_with_jitter(base: list[float], offsets: list[int]) -> list[npt.NDArray[np.float64]]:
    """One per-lead FPT per offset, each carrying the same beats shifted by a few samples."""
    return [_fpt(_5=[b + o for b in base]) for o in offsets]


def test_sync_r_peaks_votes_across_leads() -> None:
    """The multi-channel path fuses per-lead R peaks into one synced table."""
    cells = _leads_with_jitter([1000, 1800, 2600, 3400], [0, 3, -2])
    synced, per_lead = Sync_R_Peaks(cells, 1000.0)
    assert synced.shape[0] == 4
    assert len(per_lead) == 3


def test_sync_r_peaks_does_not_mutate_its_input() -> None:
    """`:118` deletes rows from FPT_Cell. MATLAB is pass-by-value; Python is not, so the port
    must copy before pruning.
    """
    cells = _leads_with_jitter([1000, 1050, 1800, 2600], [0, 4, -3])  # a 50 ms RR to prune
    before = [c.copy() for c in cells]
    Sync_R_Peaks(cells, 1000.0)
    for a, b in zip(cells, before, strict=True):
        np.testing.assert_array_equal(a, b, err_msg="Sync_R_Peaks pruned the caller's tables")


def test_sync_r_peaks_single_channel_skips_check_small_rr() -> None:
    """`:46-51`. The one-channel path returns the table verbatim -- short RRs included -- while
    every other path prunes them. Nothing in the source says so, and it is the kind of
    asymmetry a "tidy-up" would erase.
    """
    short_rr = _fpt(_5=[1000, 1100, 1900, 2700, 3500])  # a 100 ms RR the multi-lead path removes
    assert (np.diff(short_rr[:, 5]) / 1000.0 * 1000.0).min() <= 250.0

    synced, cell = Sync_R_Peaks([short_rr], 1000.0)
    np.testing.assert_array_equal(synced, short_rr)  # verbatim: all five beats survive
    np.testing.assert_array_equal(cell[0], short_rr)

    pruned, _ = Check_Small_RR(short_rr.copy(), 1000.0)
    assert pruned.shape[0] < short_rr.shape[0], "every other path would have removed a beat"


def test_b3_sync_r_peaks_has_no_empty_guard() -> None:
    """B3. All-empty leads leave nothing to vote on, and ``:123`` indexes an empty array --
    ``MATLAB:badsubscript``. Asserting the identifier means the port raised for MATLAB's
    reason, not merely that something blew up.
    """
    empty = [np.zeros((0, 13)) for _ in range(3)]
    with fidelity("matlab"), pytest.raises(MatlabIndexError) as exc:
        Sync_R_Peaks(empty, 1000.0)
    assert exc.value.identifier == "MATLAB:badsubscript"
    assert isinstance(exc.value, IndexError), "callers who only want IndexError must get it"

    # `fixed`: the guard both siblings already have (Sync_Beats.m:158, Sync_Channels.m:161).
    with fidelity("fixed"):
        synced, cell = Sync_R_Peaks(empty, 1000.0)
    assert synced.shape == (0, 13)
    assert len(cell) == 3
