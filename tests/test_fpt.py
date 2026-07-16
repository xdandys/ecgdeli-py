"""The FPT model and the 1-based <-> 0-based adapter (DESIGN.md: D4, FPT sentinels).

Stage 3's gate names the round-trip property -- ``to_matlab(to_python(x)) == x`` for
randomised tables including sentinel cells -- and calls it "the test that catches the -1
bug."

**It is not.** ``test_the_round_trip_alone_cannot_prove_the_shift_is_right`` below builds the
naive adapter the plan warns about, and shows it passing the round-trip perfectly. Any
injective encoding does; so does a ``+1`` adapter that hands out every position one sample
late. The round-trip pins that the decode is *reversible*, and nothing whatsoever about
whether it is *right*.

Three tests carry this gate, and only one of them is in the plan:

* the round-trip                            -- reversibility
* ``test_missing_cells_are_not_usable_indices`` -- the `-1` bug specifically
* ``test_zero_based_positions_land_on_real_r_peaks`` -- the shift's DIRECTION

See PORTING-PLAN E14.
"""

from __future__ import annotations

import numpy as np
import pytest

from ecgdeli.fpt import (
    FPT,
    FPT_COLUMNS,
    MISSING,
    N_COLUMNS,
    N_WAVES,
    CellState,
    Wave,
)
from tests.conftest import GOLDEN_DIR, assert_fpt_equal

SNIPPETS = sorted(p.stem for p in (GOLDEN_DIR / "snippets_fpt").glob("*.npz"))


def random_table(rng: np.random.Generator, n_beats: int) -> np.typing.NDArray[np.float64]:
    """An N x 13 table whose index cells are drawn from all three states."""
    table = np.zeros((n_beats, N_COLUMNS), dtype=np.float64)
    for r in range(n_beats):
        for c in range(N_WAVES):
            roll = rng.integers(0, 10)
            if roll < 7:
                table[r, c] = float(rng.integers(1, 100_000))  # a valid 1-based index
            elif roll < 9:
                table[r, c] = 0.0  # not detected
            else:
                table[r, c] = np.nan  # detection failed
        table[r, N_WAVES] = float(rng.choice([0.0, 1.0, 2.0, 7.0]))
    return table


# ---------------------------------------------------------------- gate item 1: round-trip


def test_round_trip_random_tables() -> None:
    """``to_matlab(from_matlab(x)) == x``, sentinel cells included. Gate item 1."""
    rng = np.random.default_rng(20260714)
    for _ in range(200):
        x = random_table(rng, int(rng.integers(0, 40)))
        assert_fpt_equal(FPT.from_matlab(x).to_matlab(), x)


@pytest.mark.parametrize("name", SNIPPETS)
def test_round_trip_real_goldens(golden, name: str) -> None:  # type: ignore[no-untyped-def]
    """The same, on real MATLAB output -- which arrives as uint16, not float64."""
    g = golden(f"snippets_fpt/{name}")
    if bool(np.asarray(g["threw"]).ravel()[0]):
        pytest.skip(f"{name} throws in MATLAB")

    tables = ["FPT_MultiChannel"] + [k for k in g if k.startswith("FPT_Cell_")]
    for key in tables:
        raw = np.asarray(g[key], dtype=np.float64)
        if raw.size == 0:
            continue
        assert_fpt_equal(FPT.from_matlab(raw).to_matlab(), raw)


# -------------------------------------------- the negative control: why gate item 1 is not enough


class _NaiveAdapter:
    """The adapter DESIGN.md (FPT sentinels) warns about, implemented exactly as warned.

    It is here to be *run*, not merely described. It round-trips perfectly and it is
    catastrophically wrong, which is the whole point.
    """

    @staticmethod
    def to_python(table: np.typing.NDArray[np.float64]) -> np.typing.NDArray[np.float64]:
        return table[:, :N_WAVES] - 1.0

    @staticmethod
    def to_matlab(pos: np.typing.NDArray[np.float64]) -> np.typing.NDArray[np.float64]:
        out = np.zeros((pos.shape[0], N_COLUMNS), dtype=np.float64)
        out[:, :N_WAVES] = pos + 1.0
        return out


def test_the_round_trip_alone_cannot_prove_the_shift_is_right() -> None:
    """Stage 3's headline gate passes for an adapter that silently reads the last sample.

    This is the ``test_the_guard_bites`` of Stage 3. Without it, the claim "the round-trip
    catches the -1 bug" stays an assertion in a document; with it, the claim is measured and
    false, and the two tests that DO carry the gate are load-bearing rather than decorative.
    """
    rng = np.random.default_rng(1)
    x = random_table(rng, 12)
    x[:, N_WAVES] = 0.0  # the naive adapter drops the class column; give it the easy case
    x = np.nan_to_num(x, nan=0.0)  # ...and no NaNs either. Stack the deck in its favour.

    # 1. It round-trips. Bit-exactly. Gate item 1 is GREEN for a broken adapter.
    round_tripped = _NaiveAdapter.to_matlab(_NaiveAdapter.to_python(x))
    np.testing.assert_array_equal(round_tripped, x)

    # 2. And here is what it actually produces for an undetected wave.
    naive_pos = _NaiveAdapter.to_python(x)
    undetected = x[:, :N_WAVES] == 0
    assert undetected.any(), "the fixture must contain a 'not detected' cell"
    assert np.all(naive_pos[undetected] == -1), "0 (not detected) became -1"

    signal = np.arange(100.0)
    assert signal[int(naive_pos[undetected][0])] == 99.0, (
        "-1 indexes the LAST SAMPLE of the recording. A 'not detected' P wave now has a "
        "perfectly plausible amplitude, and nothing raised."
    )

    # 3. The real adapter refuses to produce that value at all.
    real = FPT.from_matlab(x)
    assert np.all(real.positions[real.missing] == MISSING)
    assert not np.any(real.positions == -1)


# ---------------------------------------------------------------- gate item 2: the -1 bug


def test_missing_cells_are_not_usable_indices() -> None:
    """A missing fiducial point must be impossible to use as an index. Gate item 2."""
    table = np.zeros((4, N_COLUMNS), dtype=np.float64)
    table[:, Wave.R_PEAK] = [10, 20, 30, 40]  # only R detected -- the 'QRS' shape
    fpt = FPT.from_matlab(table)
    signal = np.arange(100.0)

    assert np.all(fpt.positions[fpt.missing] == MISSING)
    for forbidden in (-1, 0, len(signal) - 1):
        assert not np.any(fpt.positions[fpt.missing] == forbidden), (
            f"{forbidden} is a VALID numpy index; a missing cell holding it would silently "
            "return a real sample instead of failing"
        )

    with pytest.raises(IndexError):
        signal[fpt.p_peak]

    # The detected column still works, of course -- a poison that broke that would be useless.
    np.testing.assert_array_equal(signal[fpt.r_peak], [9.0, 19.0, 29.0, 39.0])


@pytest.mark.parametrize("length", [1, 2, 1000, 10**6])
def test_missing_is_not_an_index_for_any_length(length: int) -> None:
    """Pins WHY the poison is iinfo(int64).max, so nobody "tidies" it to -1 or 0.

    A valid index into this would need an array of 2**63 elements. That is not "unlikely",
    it is unrepresentable -- which is the difference between a proof and a bet.
    """
    assert np.iinfo(np.int64).max == MISSING
    with pytest.raises(IndexError):
        np.arange(length)[MISSING]


def test_undetected_p_wave_yields_nan_not_the_last_sample(golden) -> None:  # type: ignore[no-untyped-def]
    """Gate item 2, on real data: LUDB beat 1 genuinely has no P onset or offset."""
    g = golden("snippets_fpt/ludb__data_1")
    raw = np.asarray(g["FPT_MultiChannel"], dtype=np.float64)
    signal = np.asarray(g["isoline"], dtype=np.float64)[:, 0]

    fpt = FPT.from_matlab(raw)
    beat = int(np.argmax(fpt.not_detected[:, Wave.P_ON]))
    assert fpt.not_detected[beat, Wave.P_ON], "LUDB data_1 must have an undetected P onset"

    amp = fpt.amplitudes(signal)
    assert np.isnan(amp[beat, Wave.P_ON])
    assert amp[beat, Wave.P_ON] != signal[-1]


# ------------------------------------------- gate item 3: the QRS-only table (E15-corrected)


def test_qrs_only_golden_round_trips_with_everything_else_missing(golden) -> None:  # type: ignore[no-untyped-def]
    """Gate item 3, against a REAL Annotate_ECG_Multi(..., 'QRS') table.

    The plan's wording asks that columns "1-3 and 9-13" all report as missing. Column 13 is
    the **class label**, not a fiducial point -- its 0 is a value, not an absent detection
    (PORTING-PLAN E15). The model makes that mistake unstateable: `missing` is (N, 12) and
    `Wave` has no CLASS member. So the corrected assertion is 1-3 and 9-12 missing, with the
    class column round-tripping as the number 0.
    """
    g = golden("stage3/fpt_qrs_only")
    raw = np.asarray(g["FPT_MultiChannel"], dtype=np.float64)
    fpt = FPT.from_matlab(raw)

    detected = [Wave.QRS_ON, Wave.Q_PEAK, Wave.R_PEAK, Wave.S_PEAK, Wave.QRS_OFF]
    absent = [
        Wave.P_ON, Wave.P_PEAK, Wave.P_OFF,
        Wave.J_POINT, Wave.T_ON, Wave.T_PEAK, Wave.T_OFF,
    ]  # fmt: skip

    for w in absent:
        assert np.all(fpt.not_detected[:, w]), f"{w.name} must be NOT_DETECTED in 'QRS' mode"
    for w in detected:
        assert np.all(fpt.valid[:, w]), f"{w.name} must be detected in 'QRS' mode"

    assert np.all(fpt.beat_class == 0.0)
    assert_fpt_equal(fpt.to_matlab(), raw)


# ------------------------------------------------------- the absolute anchor: the DIRECTION


@pytest.mark.parametrize("name", SNIPPETS)
def test_positions_are_exactly_one_less_than_matlabs(golden, name: str) -> None:  # type: ignore[no-untyped-def]
    """The arithmetic anchor: 0-based == 1-based - 1, stated independently of the adapter.

    This catches any constant offset, in either direction, because it applies the inverse
    operation to the golden's own raw value. It is the *definition* of the convention, so it
    cannot be satisfied by a `+1` adapter -- but being definitional, it also cannot tell us
    that the convention is the right one. That is the next test's job.
    """
    g = golden(f"snippets_fpt/{name}")
    if bool(np.asarray(g["threw"]).ravel()[0]):
        pytest.skip(f"{name} throws in MATLAB")

    raw = np.asarray(g["FPT_MultiChannel"], dtype=np.float64)
    fpt = FPT.from_matlab(raw)
    np.testing.assert_array_equal(fpt.r_peak + 1, raw[:, 5].astype(np.int64))


def test_zero_based_positions_land_on_the_real_r_peaks(golden) -> None:  # type: ignore[no-untyped-def]
    """**The absolute anchor.** The shift's DIRECTION, checked against the signal itself.

    An R peak is where the QRS is biggest, so ``|signal[fpt.r_peak]|`` should be *maximal*
    at the correct shift and fall away on either side. Pooled over every committed record,
    every lead and every beat, and normalised per lead so a large-amplitude lead cannot
    carry the result.

    Pooling is not laziness -- a per-beat version of this is **not sound**, and the first
    draft of this test was wrong for exactly that reason. ``QRS_Detection`` decimates by
    ``r = floor(fs/400)``, so at 1000 Hz the R peak is chosen on a 500 Hz grid and can sit
    one full-rate sample off the true extremum; and ``nstdb__118e06`` is the *noise* record,
    where "the extremum" barely means anything per-beat. The aggregate survives both.

    Measured: 0.850 at the correct shift, against 0.823 at -1 and 0.816 at +1, over 45
    leads -- strictly ordered, and monotonically decreasing away from zero.
    """
    scores: dict[int, float] = {-1: 0.0, 0: 0.0, 1: 0.0}
    n_leads = 0

    for name in SNIPPETS:
        g = golden(f"snippets_fpt/{name}")
        if bool(np.asarray(g["threw"]).ravel()[0]):
            continue
        iso = np.asarray(g["isoline"], dtype=np.float64)

        for lead in range(int(np.asarray(g["nleads"]).ravel()[0])):
            key = f"FPT_Cell_{lead + 1:02d}"
            if key not in g or np.asarray(g[key]).size == 0:
                continue
            fpt = FPT.from_matlab(np.asarray(g[key], dtype=np.float64))
            signal = iso[:, lead]
            scale = float(np.abs(signal).max()) + 1e-12

            for shift in scores:
                idx = np.clip(fpt.r_peak + shift, 0, signal.size - 1)
                scores[shift] += float(np.mean(np.abs(signal[idx]))) / scale
            n_leads += 1

    assert n_leads > 0
    mean = {s: v / n_leads for s, v in scores.items()}
    assert mean[0] > mean[-1] and mean[0] > mean[1], (
        f"the QRS is not biggest at the position the adapter hands out: {mean}. "
        "The shift's direction is wrong -- and note this is the ONLY test that can say so. "
        "A +1 adapter passes the round-trip and every sentinel test in this file."
    )


# ---------------------------------------------------------------- column 13


def test_class_column_is_never_shifted() -> None:
    """The adversarial table: R == 5 *and* class == 5. A correct shift moves exactly one."""
    table = np.zeros((3, N_COLUMNS), dtype=np.float64)
    table[:, Wave.R_PEAK] = 5.0
    table[:, N_WAVES] = 5.0

    fpt = FPT.from_matlab(table)
    np.testing.assert_array_equal(fpt.r_peak, [4, 4, 4])  # 1-based 5 -> 0-based 4
    np.testing.assert_array_equal(fpt.beat_class, [5.0, 5.0, 5.0])  # a label: untouched
    np.testing.assert_array_equal(fpt.to_matlab()[:, N_WAVES], [5.0, 5.0, 5.0])


def test_class_column_takes_values_no_index_could() -> None:
    """It is not validated, not sentinel-decoded, and not integrality-checked."""
    table = np.zeros((2, N_COLUMNS), dtype=np.float64)
    table[:, Wave.R_PEAK] = [10.0, 20.0]
    table[:, N_WAVES] = [-3.0, np.nan]  # negative and NaN: both illegal in an index column

    fpt = FPT.from_matlab(table)
    assert fpt.beat_class[0] == -3.0
    assert np.isnan(fpt.beat_class[1])
    assert fpt.missing.shape == (2, N_WAVES), "the class column has no missing state"
    assert_fpt_equal(fpt.to_matlab(), table)


def test_wave_enum_covers_exactly_the_twelve_index_columns() -> None:
    """Pins the 12/13 split against a future edit that "helpfully" adds Wave.CLASS."""
    assert len(Wave) == N_WAVES == 12
    assert len(FPT_COLUMNS) == N_COLUMNS == 13
    assert "CLASS" not in Wave.__members__


# ---------------------------------------------------------------- the boundary


def test_from_matlab_rejects_a_pre_shifted_table() -> None:
    """The D4 bug becomes a tripwire at the cheapest place to catch it."""
    table = np.zeros((2, N_COLUMNS), dtype=np.float64)
    table[:, Wave.R_PEAK] = [10.0, 20.0]
    table[0, Wave.P_ON] = -1.0  # the signature of `raw - 1`

    with pytest.raises(ValueError, match="already been shifted to 0-based"):
        FPT.from_matlab(table)


@pytest.mark.parametrize(
    ("cell", "match"),
    [
        (-7.0, "cannot be negative"),
        (3.5, "whole samples"),
        (np.inf, "infinite"),
    ],
)
def test_from_matlab_rejects_impossible_cells(cell: float, match: str) -> None:
    table = np.zeros((2, N_COLUMNS), dtype=np.float64)
    table[:, Wave.R_PEAK] = [10.0, 20.0]
    table[0, Wave.T_PEAK] = cell
    with pytest.raises(ValueError, match=match):
        FPT.from_matlab(table)


@pytest.mark.parametrize("width", [12, 14])
def test_from_matlab_rejects_the_wrong_width(width: int) -> None:
    with pytest.raises(ValueError, match=f"N x {N_COLUMNS}"):
        FPT.from_matlab(np.zeros((3, width)))


def test_from_matlab_accepts_what_matlab_really_emits() -> None:
    """uint16 goldens, empty tables, an R of 0, and out-of-range indices are all legal."""
    # uint16 -- how every committed FPT golden comes back off disk.
    u16 = np.zeros((2, N_COLUMNS), dtype=np.uint16)
    u16[:, Wave.R_PEAK] = [10, 20]
    assert len(FPT.from_matlab(u16)) == 2

    # MATLAB's empty FPT is `[]` -- 0x0, not 0x13 (Sync_Beats.m:160).
    empty = FPT.from_matlab(np.zeros((0, 0)))
    assert len(empty) == 0
    assert empty.to_matlab().shape == (0, N_COLUMNS)

    # R == 0. Annotate_ECG_Multi.m:82 rejects this, but only on its supplied-FPT path; a
    # lead-wise table with an undetected R is legal and Sync_Beats handles it.
    r_zero = np.zeros((2, N_COLUMNS), dtype=np.float64)
    r_zero[1, Wave.R_PEAK] = 20.0
    assert FPT.from_matlab(r_zero).not_detected[0, Wave.R_PEAK]

    # Past the end of the signal. from_matlab does not know the signal, and cannot judge.
    far = np.zeros((1, N_COLUMNS), dtype=np.float64)
    far[0, Wave.T_OFF] = 10**9
    assert FPT.from_matlab(far).valid[0, Wave.T_OFF]


# ---------------------------------------------------------------- accessors


def test_amplitudes_out_of_range(golden) -> None:  # type: ignore[no-untyped-def]
    """Out-of-range indices are ROUTINE. INCART beat 7 has a T offset past the record end."""
    g = golden("snippets_fpt/incartdb__I01")
    raw = np.asarray(g["FPT_MultiChannel"], dtype=np.float64)
    signal = np.asarray(g["isoline"], dtype=np.float64)[:, 0]

    fpt = FPT.from_matlab(raw)
    over = fpt.valid & (fpt.positions >= signal.size)
    assert over.any(), "INCART I01 must have a fiducial point past the end of the signal"
    beat, col = (int(v) for v in np.argwhere(over)[0])

    # Default: NaN. NOT signal[-1], which is what clamping would give and what the whole
    # module exists to avoid.
    amp = fpt.amplitudes(signal)
    assert np.isnan(amp[beat, col])

    # Opt in to MATLAB's own behaviour (ExtractAmplitudeFeaturesFromFPT.m:49).
    clamped = fpt.amplitudes(signal, out_of_range="clamp")
    assert clamped[beat, col] == signal[-1]

    with pytest.raises(IndexError, match="past the end"):
        fpt.amplitudes(signal, out_of_range="raise")


def test_amplitudes_requires_one_lead() -> None:
    fpt = FPT.from_matlab(np.zeros((1, N_COLUMNS)))
    with pytest.raises(ValueError, match="per-lead"):
        fpt.amplitudes(np.zeros((100, 12)))


def test_intervals_propagate_nan_and_are_shift_invariant() -> None:
    table = np.zeros((3, N_COLUMNS), dtype=np.float64)
    table[:, Wave.QRS_ON] = [100.0, 1100.0, 2100.0]
    table[:, Wave.R_PEAK] = [120.0, 1120.0, 2120.0]
    table[:, Wave.T_OFF] = [400.0, 0.0, 2400.0]  # beat 2's T offset was never detected

    iv = FPT.from_matlab(table).intervals(fs=1000.0)

    # Shift-invariance: a difference is the same in both coordinate systems, which is
    # exactly why D4's blast radius is narrow.
    assert iv.qt[0] == pytest.approx(300.0)
    assert iv.qt[2] == pytest.approx(300.0)
    assert np.isnan(iv.qt[1]), "a missing endpoint must propagate NaN, not compute from 0"

    np.testing.assert_allclose(iv.rr[:2], [1000.0, 1000.0])
    assert np.isnan(iv.rr[-1]), "the last beat has no successor"


# ---------------------------------------------------------------- model integrity


def test_fpt_is_immutable() -> None:
    """Frozen protects the bindings; the buffers need protecting too."""
    fpt = FPT.from_matlab(np.zeros((2, N_COLUMNS)))
    with pytest.raises(ValueError, match="read-only"):
        fpt.positions[0, 0] = -1

    # dataclass(eq=True) would compare arrays with == and then bool() the result, raising
    # "truth value of an array is ambiguous". This must return a plain bool.
    other = FPT.from_matlab(np.zeros((2, N_COLUMNS)))
    assert isinstance(fpt == other, bool)
    assert fpt == other


def test_state_and_positions_cannot_disagree() -> None:
    positions = np.full((1, N_WAVES), MISSING, dtype=np.int64)
    state = np.full((1, N_WAVES), CellState.VALID, dtype=np.int8)  # a lie
    with pytest.raises(ValueError, match="disagree"):
        FPT(positions, state, np.zeros(1))
