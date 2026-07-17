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

from ecgdeli._matlab.processing import QRS_Detection
from ecgdeli.fpt import (
    FPT,
    FPT_COLUMNS,
    MISSING,
    N_COLUMNS,
    N_WAVES,
    CellState,
    Wave,
)
from tests._synth import real_ecg
from tests.conftest import assert_fpt_equal

#: The committed oracle records -- real multi-lead signals, used for the directional anchor.
ORACLE_RECORDS = [
    "mitdb__106", "qtdb__sel100", "edb__e0103", "incartdb__I01",
    "ludb__data_1", "nstdb__118e06", "ptbdb__patient104_s0306lre",
    "ptbxl__records500_00000_00001_hr",
]  # fmt: skip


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


def test_undetected_p_wave_yields_nan_not_the_last_sample() -> None:
    """Gate item 2, on the amplitude path: an undetected P onset must sample to NaN, not to
    the last sample of the recording (which is where a naive ``signal[-1]`` would land).
    """
    table = np.zeros((4, N_COLUMNS), dtype=np.float64)
    table[:, Wave.R_PEAK] = [10, 20, 30, 40]
    table[2, Wave.P_ON] = 15.0  # only beat 3 has a detected P onset; the rest are 0 (missing)
    fpt = FPT.from_matlab(table)
    signal = np.arange(100.0)

    beat = 0
    assert fpt.not_detected[beat, Wave.P_ON]
    amp = fpt.amplitudes(signal)
    assert np.isnan(amp[beat, Wave.P_ON])
    assert amp[beat, Wave.P_ON] != signal[-1]


# ------------------------------------------- gate item 3: the QRS-only table (E15-corrected)


def test_qrs_only_table_reports_everything_else_missing() -> None:
    """Gate item 3, on a QRS-only table (columns 4-8 detected, the rest absent).

    Column 13 is the **class label**, not a fiducial point -- its 0 is a value, not an absent
    detection (E15). The model makes that mistake unstateable: `missing` is (N, 12) and `Wave`
    has no CLASS member. So the assertion is 1-3 and 9-12 missing, with the class column
    round-tripping as the number 0.
    """
    raw = np.zeros((6, N_COLUMNS), dtype=np.float64)
    for w, base in zip(
        [Wave.QRS_ON, Wave.Q_PEAK, Wave.R_PEAK, Wave.S_PEAK, Wave.QRS_OFF],
        [90, 95, 100, 105, 110],
        strict=True,
    ):
        raw[:, w] = base + 200 * np.arange(6)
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


def test_zero_based_positions_land_on_the_real_r_peaks() -> None:
    """**The absolute anchor.** The shift's DIRECTION, checked against the signal itself.

    An R peak is where the QRS is biggest, so ``|signal[fpt.r_peak]|`` should be *maximal* at
    the correct shift and fall away on either side. Pooled over every committed oracle record,
    every lead and every beat, and normalised per lead so a large-amplitude lead cannot carry
    the result.

    Pooling is not laziness -- a per-beat version is **not sound**: ``QRS_Detection`` decimates
    by ``r = floor(fs/400)``, so the R peak can sit one full-rate sample off the true extremum,
    and ``nstdb__118e06`` is the noise record where "the extremum" barely means anything
    per-beat. The aggregate survives both. A ``+1`` adapter passes the round-trip and every
    sentinel test in this file; only this one can say the direction is wrong.
    """
    scores: dict[int, float] = {-1: 0.0, 0: 0.0, 1: 0.0}
    n_leads = 0

    for record_id in ORACLE_RECORDS:
        signal, fs = real_ecg(record_id)
        for lead in range(signal.shape[1]):
            x = signal[:, lead]
            raw = QRS_Detection(x, fs)
            if raw.shape[0] < 3:
                continue
            fpt = FPT.from_matlab(raw)
            scale = float(np.abs(x).max()) + 1e-12
            for shift in scores:
                idx = np.clip(fpt.r_peak + shift, 0, x.size - 1)
                scores[shift] += float(np.mean(np.abs(x[idx]))) / scale
            n_leads += 1

    assert n_leads > 0
    mean = {s: v / n_leads for s, v in scores.items()}
    assert mean[0] > mean[-1] and mean[0] > mean[1], (
        f"the QRS is not biggest at the position the adapter hands out: {mean}. "
        "The shift's direction is wrong."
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


def test_amplitudes_out_of_range() -> None:
    """Out-of-range indices are ROUTINE -- a T offset can land past the record end (INCART does
    it on real data). The default samples them to NaN, never ``signal[-1]``.
    """
    signal = np.arange(100.0)
    table = np.zeros((2, N_COLUMNS), dtype=np.float64)
    table[:, Wave.R_PEAK] = [10.0, 20.0]
    table[1, Wave.T_OFF] = 150.0  # 1-based -> 0-based 149, past the 100-sample signal
    fpt = FPT.from_matlab(table)
    beat, col = 1, Wave.T_OFF
    assert fpt.valid[beat, col] and fpt.positions[beat, col] >= signal.size

    # Default: NaN. NOT signal[-1], which is what clamping would give.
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
