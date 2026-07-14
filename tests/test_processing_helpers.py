"""The four Stage-3 helpers, against MATLAB goldens.

Every case here ships the input it was called with, so ``y == f(x)`` holds for the ``x`` on
disk -- the lesson of PORTING-PLAN E11, where a golden shipped ``x_5s`` beside ``f(x_full)``
and a *correct* port failed it.

The coverage that matters is ``Check_Small_RR``'s ``while`` loop, which is where B6 lives.
None of the 12 committed snippet FPTs reaches it: their shortest RR is 256 ms
(PORTING-PLAN E17). ``test_the_check_small_rr_goldens_actually_enter_the_loop`` is the
tripwire that keeps it that way -- a golden set that cannot see the bug it exists to pin is
worthless, and it fails silently rather than loudly.
"""

from __future__ import annotations

import numpy as np
import pytest

from ecgdeli._errors import MatlabIndexError
from ecgdeli._fidelity import fidelity
from ecgdeli._matlab.processing import (
    Check_Position_ECG_Waves,
    Check_Small_RR,
    Sync_R_Peaks,
    l_operator,
)
from tests.conftest import GOLDEN_DIR, assert_close, assert_fpt_equal

SYNC_RECORDS = sorted(p.stem for p in (GOLDEN_DIR / "stage3").glob("sync_r_peaks__*.npz"))


def cases(g: dict[str, np.typing.NDArray[np.generic]]) -> list[int]:
    """The indices of a cell-array golden, in order."""
    return sorted(int(k.split("__")[1]) for k in g if k.startswith("name__"))


def name_of(g: dict[str, np.typing.NDArray[np.generic]], i: int) -> str:
    return str(np.asarray(g[f"name__{i:03d}"]).ravel()[0])


def table(g: dict[str, np.typing.NDArray[np.generic]], key: str) -> np.typing.NDArray[np.float64]:
    """An FPT out of a golden. Empty MATLAB arrays come back (1,0) or (0,0), not (0,13)."""
    arr = np.asarray(g[key], dtype=np.float64)
    return arr.reshape(0, 13) if arr.size == 0 else arr


def index_vector(
    g: dict[str, np.typing.NDArray[np.generic]], key: str
) -> np.typing.NDArray[np.intp]:
    return np.asarray(g[key], dtype=np.float64).ravel().astype(np.intp)


# ---------------------------------------------------------------- l_operator


def test_l_operator_matches_the_golden(golden) -> None:  # type: ignore[no-untyped-def]
    g = golden("stage3/l_operator")
    for i in cases(g):
        nm = name_of(g, i)
        x = np.asarray(g[f"x__{i:03d}"], dtype=np.float64)
        y = np.asarray(g[f"y__{i:03d}"], dtype=np.float64)
        opt_raw = np.asarray(g[f"opt__{i:03d}"]).ravel()
        opt = str(opt_raw[0]) if opt_raw.size and str(opt_raw[0]) else None

        got = l_operator(x, y, opt)
        assert_close(got, float(np.asarray(g["lop"]).ravel()[i]), what=f"l_operator/{nm}")


def test_l_operator_degenerate_all_zero_is_one() -> None:
    """`:87` -- two dead leads are "identical", not 0/0. And centering can CREATE this case."""
    assert l_operator(np.zeros(5), np.zeros(5)) == 1.0
    assert l_operator(np.ones(5), np.ones(5), "centered") == 1.0


def test_l_operator_error_paths(golden) -> None:  # type: ignore[no-untyped-def]
    """MATLAB's three error paths, pinned by the golden and reproduced."""
    g = golden("stage3/l_operator_errors")
    for key in ("err_length", "err_option", "err_matrix", "err_empty"):
        assert bool(np.asarray(g[f"{key}__threw"]).ravel()[0]), f"{key} must throw in MATLAB"

    with pytest.raises(ValueError, match="same length"):
        l_operator([1, 2, 3], [1, 2])
    with pytest.raises(ValueError, match="'centered' or 'non_centered'"):
        l_operator([1, 2], [1, 2], "nonsense")
    with pytest.raises(ValueError, match="standing vector"):
        l_operator(np.ones((3, 2)), np.ones((3, 2)))
    with pytest.raises(ValueError, match="standing vector"):
        l_operator([], [])


# ---------------------------------------------------- Check_Position_ECG_Waves


def test_check_position_matches_the_golden(golden) -> None:  # type: ignore[no-untyped-def]
    g = golden("stage3/check_position_ecg_waves")
    for i in cases(g):
        nm = name_of(g, i)
        got_fpt, got_removed = Check_Position_ECG_Waves(table(g, f"in_FPT__{i:03d}"))

        assert_fpt_equal(got_fpt, table(g, f"out_FPT__{i:03d}"))
        np.testing.assert_array_equal(
            got_removed,
            index_vector(g, f"removed_index__{i:03d}"),
            err_msg=f"check_position/{nm}: removed_index (1-based, callers index with it)",
        )


def test_a_qrs_only_table_is_never_checked(golden) -> None:  # type: ignore[no-untyped-def]
    """`:54` -- with fewer than two waves present, the whole body is skipped.

    So running Check_Position_ECG_Waves on an `annotate(..., 'QRS')` result removes nothing,
    no matter how disordered it is. That is not an oversight to route around; it is what the
    goldens say, and Sync_Beats relies on it.
    """
    g = golden("stage3/fpt_qrs_only")
    raw = np.asarray(g["FPT_MultiChannel"], dtype=np.float64)

    checked, removed = Check_Position_ECG_Waves(raw)
    assert removed.size == 0
    assert_fpt_equal(checked, raw)


# ---------------------------------------------------------------- Check_Small_RR


def test_check_small_rr_synthetic(golden) -> None:  # type: ignore[no-untyped-def]
    g = golden("stage3/check_small_rr_synth")
    fs_all = np.asarray(g["fs"], dtype=np.float64).ravel()
    for i in cases(g):
        nm = name_of(g, i)
        got_fpt, got_removed = Check_Small_RR(table(g, f"in_FPT__{i:03d}"), float(fs_all[i]))

        assert_fpt_equal(got_fpt, table(g, f"out_FPT__{i:03d}"))
        np.testing.assert_array_equal(
            got_removed,
            index_vector(g, f"removed_index__{i:03d}"),
            err_msg=f"check_small_rr/{nm}: removed_index",
        )


def test_check_small_rr_on_real_detections(golden) -> None:  # type: ignore[no-untyped-def]
    """The 7 corpus records whose voted R table actually has a sub-250 ms interval."""
    g = golden("stage3/check_small_rr_real")
    fs_all = np.asarray(g["fs"], dtype=np.float64).ravel()
    for i in cases(g):
        nm = name_of(g, i)
        got_fpt, got_removed = Check_Small_RR(table(g, f"in_FPT__{i:03d}"), float(fs_all[i]))

        assert_fpt_equal(got_fpt, table(g, f"out_FPT__{i:03d}"))
        np.testing.assert_array_equal(
            got_removed, index_vector(g, f"removed_index__{i:03d}"), err_msg=f"real/{nm}"
        )


def test_the_check_small_rr_goldens_actually_enter_the_loop(golden) -> None:  # type: ignore[no-untyped-def]
    """The tripwire for PORTING-PLAN E17. The cheapest test here, and the one that matters.

    Every committed snippet FPT has a minimum RR of 256 ms, so `while ~isempty(RR250pos)`
    never runs on any of them -- and B6 is inside it. A Check_Small_RR golden built only
    from clean records would pass against a port that omitted the loop entirely. Assert that
    the goldens we ship do reach it, on both synthetic and real inputs.
    """
    for group, want in (("check_small_rr_synth", 5), ("check_small_rr_real", 7)):
        g = golden(f"stage3/{group}")
        fs_all = np.asarray(g["fs"], dtype=np.float64).ravel()
        fired = 0
        for i in cases(g):
            fpt_in = table(g, f"in_FPT__{i:03d}")
            if fpt_in.shape[0] < 2:
                continue
            rr = np.abs(np.diff(fpt_in[:, 5])) / float(fs_all[i]) * 1000.0
            removed = index_vector(g, f"removed_index__{i:03d}")
            if np.any(rr <= 250.0):
                assert removed.size > 0, f"{group}[{i}] has a short RR but removed nothing"
                fired += 1
        assert fired >= want, (
            f"only {fired} {group} golden(s) enter Check_Small_RR's while loop; B6 lives "
            "inside it and would be untested (PORTING-PLAN E17)"
        )


def test_b6_the_roughness_comparison_is_inverted(golden) -> None:  # type: ignore[no-untyped-def]
    """B6, demonstrated rather than asserted -- and the strict/fixed pair.

    Golden case `roughness_drops_true_beat_A`: a spurious detection at 2700 sits 100 ms
    after the true beat at 2600, in an otherwise perfect 800 ms rhythm. Dropping the
    spurious beat restores that rhythm exactly. MATLAB drops the TRUE one.
    """
    g = golden("stage3/check_small_rr_synth")
    idx = next(i for i in cases(g) if name_of(g, i) == "roughness_drops_true_beat_A")
    fpt_in = table(g, f"in_FPT__{idx:03d}")

    with fidelity("matlab"):
        strict, strict_removed = Check_Small_RR(fpt_in, 1000.0)
    with fidelity("fixed"):
        fixed, fixed_removed = Check_Small_RR(fpt_in, 1000.0)

    # Parity first: strict must reproduce the golden, bit for bit.
    assert_fpt_equal(strict, table(g, f"out_FPT__{idx:03d}"))

    # MATLAB keeps the artefact at 2700 and deletes the real beat at 2600...
    np.testing.assert_array_equal(strict_removed, [3])
    assert 2600.0 not in strict[:, 5]
    assert 2700.0 in strict[:, 5]

    # ...leaving a rhythm that is measurably more ragged than the one it threw away.
    def roughness(r: np.typing.NDArray[np.float64]) -> float:
        return float(np.sum(np.abs(np.diff(np.diff(r)))))

    assert roughness(fixed[:, 5]) < roughness(strict[:, 5])
    assert roughness(fixed[:, 5]) == 0.0, "dropping the artefact restores a perfect rhythm"

    # `fixed` drops the artefact instead. Both arms of the `if` are covered by case B.
    np.testing.assert_array_equal(fixed_removed, [4])
    assert 2600.0 in fixed[:, 5]
    assert 2700.0 not in fixed[:, 5]


def test_check_small_rr_boundary_is_inclusive(golden) -> None:  # type: ignore[no-untyped-def]
    """`:48` is `RR <= 250`, and the two goldens differ by a single sample across it."""
    g = golden("stage3/check_small_rr_synth")
    at = next(i for i in cases(g) if name_of(g, i) == "boundary_exactly_250")
    over = next(i for i in cases(g) if name_of(g, i) == "boundary_251")

    assert index_vector(g, f"removed_index__{at:03d}").size == 1, "250 ms is removed"
    assert index_vector(g, f"removed_index__{over:03d}").size == 0, "251 ms is kept"


# ---------------------------------------------------------------- Sync_R_Peaks


@pytest.mark.parametrize("record", SYNC_RECORDS)
def test_sync_r_peaks_matches_the_golden(golden, record: str) -> None:  # type: ignore[no-untyped-def]
    g = golden(f"stage3/{record}")
    n_leads = int(np.asarray(g["nleads"]).ravel()[0]) if "nleads" in g else 1
    fs = float(np.asarray(g["fs"]).ravel()[0])

    cell_in = [table(g, f"in_FPT_Cell_{c:02d}") for c in range(1, n_leads + 1)]
    got_synced, got_cell = Sync_R_Peaks(cell_in, fs)

    assert_fpt_equal(got_synced, table(g, "out_FPT_Synced"))
    for c in range(1, n_leads + 1):
        assert_fpt_equal(got_cell[c - 1], table(g, f"out_FPT_Cell_{c:02d}"))


def test_sync_r_peaks_does_not_mutate_its_input(golden) -> None:  # type: ignore[no-untyped-def]
    """`:118` deletes rows from FPT_Cell. MATLAB is pass-by-value; Python is not."""
    g = golden("stage3/sync_r_peaks__mitdb__106")
    n_leads = int(np.asarray(g["nleads"]).ravel()[0])
    cell_in = [table(g, f"in_FPT_Cell_{c:02d}") for c in range(1, n_leads + 1)]
    before = [c.copy() for c in cell_in]

    Sync_R_Peaks(cell_in, float(np.asarray(g["fs"]).ravel()[0]))

    for a, b in zip(cell_in, before, strict=True):
        np.testing.assert_array_equal(a, b, err_msg="Sync_R_Peaks pruned the caller's tables")


def test_sync_r_peaks_single_channel_skips_check_small_rr(golden) -> None:  # type: ignore[no-untyped-def]
    """`:46-51`. The one-channel path returns the table verbatim -- short RRs included.

    Every other path prunes them. Nothing in the source says so, and it is the kind of
    asymmetry a "tidy-up" would erase.
    """
    for name in ("sync_r_peaks__single_channel", "sync_r_peaks__single_channel_short_rr"):
        g = golden(f"stage3/{name}")
        fs = float(np.asarray(g["fs"]).ravel()[0])
        fpt_in = table(g, "in_FPT_Cell_01")

        synced, cell = Sync_R_Peaks([fpt_in], fs)
        assert_fpt_equal(synced, table(g, "out_FPT_Synced"))
        assert_fpt_equal(cell[0], table(g, "out_FPT_Cell_01"))
        assert_fpt_equal(synced, fpt_in)

    # ...and the case that gives the assertion above any teeth. A per-lead FPT is already
    # short-RR-free -- QRS_Detection strips them at its own :475 -- so "nothing was removed"
    # is vacuously true for it, and the first version of this test proved nothing at all.
    # `..._short_rr` feeds the single-channel path a table that DOES carry a 100 ms RR.
    # MATLAB returns all five beats. Every other path in this function would delete one.
    g = golden("stage3/sync_r_peaks__single_channel_short_rr")
    fpt_in = table(g, "in_FPT_Cell_01")
    rr = np.abs(np.diff(fpt_in[:, 5])) / float(np.asarray(g["fs"]).ravel()[0]) * 1000.0
    assert np.any(rr <= 250.0), "the fixture must carry a short RR or it proves nothing"

    pruned, _ = Check_Small_RR(fpt_in, 1000.0)
    assert pruned.shape[0] < fpt_in.shape[0], "Check_Small_RR would have removed a beat..."
    assert table(g, "out_FPT_Synced").shape[0] == fpt_in.shape[0], "...and MATLAB kept it"


def test_b3_sync_r_peaks_has_no_empty_guard(golden) -> None:  # type: ignore[no-untyped-def]
    """B3 -- and the first time a crash golden is used as a GATE rather than a note.

    The golden pins MATLAB's identifier. Asserting it means the port raised for MATLAB's
    reason, not merely that something blew up -- which a typo also achieves.
    """
    g = golden("crash/B3_sync_r_peaks_empty")
    assert bool(np.asarray(g["threw"]).ravel()[0])
    identifier = str(np.asarray(g["identifier"]).ravel()[0])

    empty = [np.zeros((0, 13)) for _ in range(3)]

    with fidelity("matlab"), pytest.raises(MatlabIndexError) as exc:
        Sync_R_Peaks(empty, 1000.0)
    assert exc.value.identifier == identifier == "MATLAB:badsubscript"
    assert isinstance(exc.value, IndexError), "callers who only want IndexError must get it"

    # `fixed`: the guard both siblings already have (Sync_Beats.m:158, Sync_Channels.m:161).
    with fidelity("fixed"):
        synced, cell = Sync_R_Peaks(empty, 1000.0)
    assert synced.shape == (0, 13)
    assert len(cell) == 3
