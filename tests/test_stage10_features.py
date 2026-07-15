"""Stage 10 -- ``ExtractAmplitudeFeaturesFromFPT`` / ``ExtractIntervalFeaturesFromFPT`` and the
full-pipeline parity gate.

Both feature functions are OFF the hot path (nothing in ECGdeli calls them; only
``Annotate_ExampleECG.m`` does, at the very end), so -- like Stage 9 -- their goldens bank the
FULL inputs and outputs of each, driven across the corpus through the exact example pipeline
(``ECG_High_Low_Filter`` -> ``Notch_Filter`` -> ``Isoline_Correction`` -> ``Annotate_ECG_Multi``).

The gate has four kinds of test:

1. **Feature parity (isolated)** -- run both functions on MATLAB's OWN filtered signal and OWN
   ``FPT_Cell``/``FPT_MultiChannel``, and reproduce the three feature arrays. This is immune to
   any Python detection drift (it never runs a detector), so it is EXACT on every record, Tier-1
   and Tier-2 alike.
2. **Full-pipeline parity** -- run Python ``Annotate_ECG_Multi`` + both feature functions and
   reproduce ``FPT_MultiChannel``, all ``FPT_Cell`` and the features. On the bundled example this
   runs from the RAW submodule signal (the "exact pipeline" claim of PORTING-PLAN Stage 10 gate
   part 1); across the corpus it runs from the banked filtered signal (filter-from-raw parity is
   Stage 2's gate). The E37/E38 near-tie records are pinned and xfailed, never tolerated.
3. **B25 both-arms** -- the one Stage-10 fix. Default ``"matlab"`` keeps the hard-coded ``2.*``;
   ``"fixed"`` uses the true ``1000/fs``. On the 1000 Hz example every interval exactly halves,
   and the number of entries that move is pinned to the count of finite non-zero intervals.
4. **B34/B35/B37 tripwires** -- a synthetic negative control proving the port does NOT silently
   mask ``Sync_Beats``'s ``0`` sentinels / fabricated median rows, and that column 13 stays zero.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from scipy.io import loadmat

from ecgdeli._fidelity import fidelity
from ecgdeli._matlab.filtering import ECG_High_Low_Filter, Isoline_Correction, Notch_Filter
from ecgdeli._matlab.processing import (
    Annotate_ECG_Multi,
    ExtractAmplitudeFeaturesFromFPT,
    ExtractIntervalFeaturesFromFPT,
)
from ecgdeli._matlab.processing.extract_interval_features_from_fpt import _STRICT_FACTOR
from ecgdeli.compat import maxk, mink

from .conftest import GOLDEN_DIR, GOLDEN_FULL_DIR, REPO_ROOT, assert_close, assert_fpt_equal
from .test_p_detection import KNOWN_TIE_LEADS

S10 = GOLDEN_DIR / "stage10"
S10_FULL = GOLDEN_FULL_DIR / "stage10"


def _sweeps(root: Path) -> list[Path]:
    return sorted(root.glob("sweep__*.npz")) if root.exists() else []


TIER1 = _sweeps(S10)
TIER2 = _sweeps(S10_FULL)

#: The records on which a Python full-pipeline run diverges from MATLAB on the P column, because
#: MATLAB decides the P peak by a 1-ULP amplitude difference the port cannot see (E37) -- and on
#: ``qtdb__sel104`` the tie even changes the beat count (E38). Derived from Stage 8's per-lead
#: pin so the two cannot drift apart. The feature-parity gate (isolated) is unaffected: it never
#: runs a detector.
KNOWN_TIE_RECORDS = frozenset(f"sweep__{key.split('/')[0]}" for key in KNOWN_TIE_LEADS)


def _load(path: Path) -> dict[str, npt.NDArray[Any]]:
    with np.load(path, allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


def _unstack_cell(fpt_cell_3d: npt.NDArray[Any]) -> list[npt.NDArray[np.float64]]:
    """A banked ``N x 13 x L`` stack back into the ``FPT_Cell`` list the functions expect."""
    stack = np.asarray(fpt_cell_3d, dtype=np.float64)
    return [stack[:, :, lead] for lead in range(stack.shape[2])]


def _features(g: dict[str, npt.NDArray[Any]]) -> tuple[npt.NDArray[Any], ...]:
    cell = _unstack_cell(g["FPT_Cell"])
    signal = g["signal"].astype(np.float64)
    mc = g["FPT_MultiChannel"].astype(np.float64)
    amp = ExtractAmplitudeFeaturesFromFPT(cell, signal)
    lw, sy = ExtractIntervalFeaturesFromFPT(cell, mc)  # default "matlab": the 2.* factor (B25)
    return amp, lw, sy


# --------------------------------------------------------------------------------------
# 1. Feature parity (isolated) -- exact on every record; no detector runs.
# --------------------------------------------------------------------------------------


@pytest.mark.skipif(not TIER1, reason="Tier-1 stage10 goldens missing; run `make goldens`")
@pytest.mark.parametrize("path", TIER1, ids=[p.stem for p in TIER1])
def test_tier1_features_match_matlab(path: Path) -> None:
    g = _load(path)
    amp, lw, sy = _features(g)
    assert_close(amp, g["amp"], what="amplitude features")
    assert_close(lw, g["intv_lw"], what="interval features (leadwise)")
    assert_close(sy, g["intv_sync"], what="interval features (sync)")


@pytest.mark.slow
@pytest.mark.skipif(not TIER2, reason="Tier-2 stage10 goldens not generated; run `make goldens`")
@pytest.mark.parametrize("path", TIER2, ids=[p.stem for p in TIER2])
def test_tier2_features_match_matlab(path: Path) -> None:
    g = _load(path)
    amp, lw, sy = _features(g)
    assert_close(amp, g["amp"], what="amplitude features")
    assert_close(lw, g["intv_lw"], what="interval features (leadwise)")
    assert_close(sy, g["intv_sync"], what="interval features (sync)")


# --------------------------------------------------------------------------------------
# 2. Full-pipeline parity -- Python runs the detectors too.
# --------------------------------------------------------------------------------------


def _example_raw() -> tuple[npt.NDArray[np.float64], float]:
    """The bundled PTB record, first 5 s, 12-lead @ 1000 Hz -- the exact Tier-1 cut."""
    mat = loadmat(REPO_ROOT / "porting" / "original" / "Example" / "s0273lre_signal.mat")
    return mat["signal"][:5000, :].astype(np.float64), 1000.0


def _assert_pipeline_matches(
    mc: npt.NDArray[Any],
    cell: list[npt.NDArray[Any]],
    signal: npt.NDArray[Any],
    g: dict[str, npt.NDArray[Any]],
) -> None:
    assert_fpt_equal(mc, g["FPT_MultiChannel"])
    assert len(cell) == g["FPT_Cell"].shape[2], "lead count"
    for lead, table in enumerate(cell):
        assert_fpt_equal(table, g["FPT_Cell"][:, :, lead])
    amp = ExtractAmplitudeFeaturesFromFPT(cell, signal)
    lw, sy = ExtractIntervalFeaturesFromFPT(cell, mc)
    assert_close(amp, g["amp"], what="amplitude features")
    assert_close(lw, g["intv_lw"], what="interval features (leadwise)")
    assert_close(sy, g["intv_sync"], what="interval features (sync)")


@pytest.mark.skipif(not TIER1, reason="Tier-1 stage10 goldens missing; run `make goldens`")
def test_full_pipeline_example_from_raw() -> None:
    """PORTING-PLAN Stage 10 gate part 1: the exact ``Annotate_ExampleECG.m`` pipeline, from raw.

    baseline is only plotted in the example, so the annotated path is HP/LP -> notch -> isoline.
    The bundled example is a clean 12-lead record (E24: every lead sees every beat), so it carries
    no near-tie and must match MATLAB bit-for-bit end to end -- including the filtered signal.
    """
    raw, fs = _example_raw()
    x = ECG_High_Low_Filter(raw, fs, 1, 40)
    x = Notch_Filter(x, fs, 50, 1)
    x = Isoline_Correction(x)[0]

    g = _load(S10 / "sweep__example10s.npz")
    assert_close(x, g["signal"], what="filtered signal (filter composition)")
    mc, cell = Annotate_ECG_Multi(x, fs)
    _assert_pipeline_matches(mc, cell, x, g)


@pytest.mark.slow
@pytest.mark.skipif(not TIER2, reason="Tier-2 stage10 goldens not generated; run `make goldens`")
@pytest.mark.parametrize("path", TIER2, ids=[p.stem for p in TIER2])
def test_full_pipeline_corpus(path: Path) -> None:
    """Python ``Annotate_ECG_Multi`` + features reproduce MATLAB across the corpus.

    Runs on the banked FILTERED signal (filter-from-raw parity is Stage 2's gate, and this is how
    Stage 8's e2e gate is fed too). The E37/E38 near-tie records are xfailed, pinned exactly --
    never absorbed into a tolerance, which would swallow a real bug (E37's lesson).
    """
    g = _load(path)
    if path.stem in KNOWN_TIE_RECORDS:
        pytest.xfail(f"{path.stem}: P peak undecidable at a 1-ULP tie (E37/E38)")
    signal = g["signal"].astype(np.float64)
    fs = float(g["fs"].reshape(-1)[0])
    mc, cell = Annotate_ECG_Multi(signal, fs)
    _assert_pipeline_matches(mc, cell, signal, g)


# --------------------------------------------------------------------------------------
# 3. B25 -- the samples->ms factor, both arms.
# --------------------------------------------------------------------------------------


@pytest.mark.skipif(not TIER1, reason="Tier-1 stage10 goldens missing; run `make goldens`")
def test_b25_both_arms() -> None:
    """``matlab`` keeps the hard-coded ``2.*``; ``fixed`` uses the true ``1000/fs``.

    On the 1000 Hz example the correct factor is 1, so every interval halves exactly. The move
    count is pinned to the number of finite non-zero interval entries -- not ``> 0`` (E34: a fix
    that "compiles" is not a fix that fixes; pin the count).
    """
    g = _load(S10 / "sweep__example10s.npz")
    cell = _unstack_cell(g["FPT_Cell"])
    mc = g["FPT_MultiChannel"].astype(np.float64)
    fs = float(g["fs"].reshape(-1)[0])
    assert fs == 1000.0

    lw_m, sy_m = ExtractIntervalFeaturesFromFPT(cell, mc)  # matlab: factor 2
    with fidelity("fixed"):
        lw_f, sy_f = ExtractIntervalFeaturesFromFPT(cell, mc, samplerate=fs)  # fixed: factor 1

    # matlab arm reproduces the golden (the parity claim), fixed arm halves every duration.
    assert_close(lw_m, g["intv_lw"], what="B25 matlab arm == golden")
    assert_close(lw_f, lw_m / 2.0, what="B25 fixed arm halves leadwise")
    # sync: the six durations and RR are linear in the factor; QTc is the Framingham non-linear.
    for col in (0, 1, 2, 3, 4, 5, 7):
        assert_close(sy_f[:, col], sy_m[:, col] / 2.0, what=f"B25 fixed sync col {col}")
    qtc = 1000.0 * (sy_f[:, 5] / 1000.0 + 0.154 * (1.0 - 0.001 * sy_f[:, 7]))
    assert_close(sy_f[:, 6], qtc, what="B25 fixed QTc recomputed from halved QT/RR")

    finite_nonzero = int(np.count_nonzero(np.isfinite(lw_m) & (lw_m != 0)))
    moved = int(np.count_nonzero(np.isfinite(lw_m) & (lw_m != lw_f)))
    assert moved == finite_nonzero > 0, (
        f"B25 fix should move exactly the {finite_nonzero} finite non-zero intervals, moved {moved}"
    )


def test_b25_fixed_requires_samplerate() -> None:
    """The whole point of B25 is that the function cannot know its rate: fixed mode demands it."""
    cell = [np.zeros((2, 13)), np.zeros((2, 13))]
    mc = np.zeros((2, 13))
    with fidelity("fixed"), pytest.raises(ValueError, match="samplerate"):
        ExtractIntervalFeaturesFromFPT(cell, mc)


# --------------------------------------------------------------------------------------
# 4. B34 / B35 / B37 tripwires.
# --------------------------------------------------------------------------------------


def test_b34_b35_artifacts_flow_into_features_unmasked() -> None:
    """Negative control: the port must NOT silently drop ``Sync_Beats``'s sentinels/fabrications.

    B34 leaves a ``0`` P-column sentinel in a lead that matched R but no P; B35 hands a lead that
    missed a beat the cross-channel median row. Either way the per-lead feature arrays read those
    as measurements (PARITY B34/B35, ``replicated``). A helpful port that skipped them would be a
    silent fix. Here lead 2 carries a ``0`` P peak (col 2): the amplitude clamp must read sample 1,
    and the leadwise P-wave duration must be ``2*(0-0) = 0``, not NaN or a dropped beat.
    """
    good = np.array([[100, 105, 110, 120, 122, 125, 130, 135, 140, 145, 155, 165, 0]], dtype=float)
    missed = good.copy()
    missed[0, 0:3] = 0.0  # P on/peak/off all "not detected"
    signal = np.arange(1, 401, dtype=float).reshape(-1, 2)  # sample 1 (1-based) -> signal[0]

    amp = ExtractAmplitudeFeaturesFromFPT([good, missed], signal)
    assert amp[1, 0, 0] == signal[0, 1], "B34/B35: 0 P-peak clamped to sample 1, read as a value"

    lw, _ = ExtractIntervalFeaturesFromFPT([good, missed], good)
    assert lw[1, 0, 0] == 0.0, "B34/B35: missed P gives a 0 duration, not NaN or a dropped beat"


def test_amplitude_accepts_a_1d_signal() -> None:
    """A single lead handed as a 1-D vector is one column (``.m:52`` reads ``size(signal,2)``)."""
    fpt = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0]], dtype=float)
    signal = np.arange(1.0, 21.0)  # 1-D, 20 samples
    amp = ExtractAmplitudeFeaturesFromFPT([fpt], signal)
    assert amp.shape == (12, 1, 5)
    assert amp[0, 0, 2] == signal[5]  # R peak at 1-based index 6 -> signal[5]


@pytest.mark.skipif(not (S10 / "b25_semantics.npz").exists(), reason="run `make goldens`")
def test_b25_and_qtc_constants_match_matlab() -> None:
    """Pin the constants against MATLAB while the trial license lasts (unbuyable after 2026-08-03):
    the hard-coded ``2.*`` factor, the Framingham QTc formula, and ``maxk``/``mink`` NaN-last."""
    g = _load(S10 / "b25_semantics.npz")
    assert g["strict_factor"].item() == _STRICT_FACTOR
    qt, rr = g["qt_in"].item(), g["rr_in"].item()
    qtc = 1000.0 * (qt / 1000.0 + 0.154 * (1.0 - 0.001 * rr))
    assert_close(qtc, g["qtc_framingham"], what="Framingham QTc")
    row = np.array([[10.0, np.nan, 30.0]])
    assert_close(maxk(row, 2, axis=1).ravel(), g["maxk2"].ravel(), what="maxk NaN-last")
    assert_close(mink(row, 2, axis=1).ravel(), g["mink2"].ravel(), what="mink NaN-last")


@pytest.mark.skipif(not TIER1, reason="Tier-1 stage10 goldens missing; run `make goldens`")
@pytest.mark.parametrize("path", TIER1, ids=[p.stem for p in TIER1])
def test_column_13_is_always_zero(path: Path) -> None:
    """B37 is unexercisable: column 13 is hard-coded to 0 in ``Sync_Beats``, so permuting it is
    the identity. Pin the reason, not the bug -- if a class ever lands in column 13, this bites."""
    g = _load(path)
    assert np.all(g["FPT_MultiChannel"][:, 12] == 0), "col 13 of FPT_MultiChannel must be 0 (B37)"
    assert np.all(g["FPT_Cell"][:, 12, :] == 0), "col 13 of every FPT_Cell lead must be 0 (B37)"
