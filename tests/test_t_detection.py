"""Stage 7 -- ``T_Detection``.

The gate has six parts. R3c severed it from the MATLAB goldens: the corpus checkpoint sweep
(part 1) and the `fixed`-arm counts (part 3) still read the gitignored Tier-2 ``deep`` tree and
so skip on a clean clone; everything committed now runs on ``base_ecg()`` (the regenerated
20 kHz base signal, part 2) or on the R0 oracle records (part 6). Three facts that no committed
input can reach -- B15's fs<224 crash, ``_cascade_negative`` branch 5, and B23's no-op guard
borrow -- are recorded in ``register.toml`` (see
:func:`test_the_oracle_invisible_branches_are_recorded`) rather than left as green tests.

1. **The checkpoint sweep.** All 1849 corpus lead-records x 8 checkpoints, fed MATLAB's own
   ``signal_prefiltered`` and the input FPT reconstructed from ``@exit``. Integer vectors
   exact; floats at the project tolerance. (Tier-2, ``@slow``, skips without the ``deep`` tree.)
2. **Group C** -- the branches no corpus record reaches. B13 and B19 run on **0 of 1849**
   leads; both crash paths and all three degenerate-FPT doors run on none either. Each is
   driven here on ``base_ecg()`` with a hand-tuned FPT literal, and each asserts it *took the
   branch it was written for* plus the MATLAB result the port reproduces.
3. **The `fixed`-mode gate.** ``fixed`` has no goldens and never will: each arm must move at
   least one lead, with the count pinned. (Tier-2, ``@slow``.)
4. **The blindness tests.** What the cheap gate *cannot* see (E29).
5. **The tripwires.** Three invariants that keep `:326`/`:365`'s unguarded ``pos_neg(end)``
   dead. Break any one and dead code becomes a live IndexError.
6. **Tier 1 + the end-to-end path** -- real oracle leads at every committed rate (structural
   well-formedness + a frozen self-pin), and ``Annotate_ECG_Multi(..., 'QRST')`` on the 2-lead
   records where B35's Sync_Beats-twice interaction lives.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ecgdeli._errors import MatlabIndexError, MatlabUndefinedError
from ecgdeli._fidelity import fidelity
from ecgdeli._matlab.processing import Annotate_ECG_Multi, QRS_Detection, t_detection
from ecgdeli._matlab.processing.t_detection import (
    T_Detection,
    _delineate,
    _isoline,
    _prefilter,
    _repair_isoline,
    _t_type,
    _tpeak,
    _tpos,
    _wavelet,
)
from tests._synth import base_ecg, real_ecg
from tests.conftest import GOLDEN_FULL_DIR, register

DEEP = GOLDEN_FULL_DIR / "deep"
DEEP_RECORDS = sorted(p.name for p in DEEP.iterdir() if p.is_dir()) if DEEP.exists() else []

TAGS = ("wavelet", "tpos", "isopos_raw", "isopos", "mpsp", "ttype", "tpeak", "delineate", "exit")

#: **Stage 7's one tolerance deviation**, and it is confined to the two float arrays that come
#: out of `:65-72`.
#:
#: T's input is not a filtered signal, it is a *composition* of five: Remove_PQRS, then
#: ECG_High_Low_Filter(0.3, 20), then TWO ECG_Baseline_Removal passes (median windows + a
#: pchip spline), then a subtraction. Each is exact in isolation -- Stage 2 measured the
#: filters at 7.0e-13 and Stage 6 measured `replaced_signal` at 2.2e-16 -- but the cascade
#: accumulates, and the 0.3 Hz high-pass corner is low enough that its edge transient is long.
#:
#: Measured across all 1849 corpus lead-records:
#:   worst |delta|        2.93e-11   (on a lead of RMS 0.125 -> 2.3e-10 relative)
#:   atol needed at rtol=1e-9:  max 1.95e-11, p99 6.0e-12, median 1.6e-13
#:   leads needing atol > 1e-12 (the project default): 195 / 1849
#:   leads needing atol > 1e-10:                         0 / 1849
#:
#: The number that matters is the one that is NOT here: every integer the stage emits --
#: TPOS_vector, isoPosition, T_type, TPEAK_vector, TON_vector, TOFF_vector and FPT columns
#: 9-12 -- is **exact on 1849/1849**. The drift is four orders below anything that could flip
#: a comparison, and it demonstrably never does. Logged in PARITY.md rather than hidden by
#: quietly loosening `assert_close` for everyone.
ATOL_T_CHAIN = 1e-10


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def _leads(record: str) -> list[Path]:
    return sorted((DEEP / record).glob("lead*"))


def _load_ckpts(lead: Path) -> dict[str, Any] | None:
    d = lead / "T_Detection"
    if not (d / "T_Detection__exit.npz").exists():
        return None
    return {t: np.load(d / f"T_Detection__{t}.npz") for t in TAGS}


def _inputs(g: dict[str, Any]) -> tuple[np.ndarray, float, np.ndarray]:
    """MATLAB's own inputs to ``T_Detection``, recovered from the banked checkpoints.

    ``signal_prefiltered`` (`:64`) is the raw input, saved before `:65` overwrites it.

    The **FPT** is reconstructed from ``@exit`` by zeroing columns 9-12, which is exact
    because ``T_Detection`` writes only those four columns and never changes the row count.

    Do **not** be tempted to read it from ``QRS_Detection__exit`` instead.
    ``Annotate_ECG_Multi.m:117`` runs ``Sync_Beats`` **before** `:128` calls ``T_Detection``,
    so the table T is handed is the *synced* one, not the per-lead detector's output. They
    differ (Stage 5, B35: the cross-channel median row is fabricated for missed beats), and
    the sweep would fail for a reason that has nothing to do with this stage.
    """
    sig = np.asarray(g["wavelet"]["signal_prefiltered"], dtype=np.float64).ravel()
    fs = float(np.asarray(g["exit"]["samplerate"]).ravel()[0])
    fpt_out = np.asarray(g["exit"]["FPT"], dtype=np.float64)
    fpt_in = fpt_out.copy()
    fpt_in[:, 8:12] = 0.0
    return sig, fs, fpt_in


def _stages(sig: np.ndarray, fs: float, fpt: np.ndarray) -> dict[str, Any]:
    """Run every stage and return each one's outputs, keyed by checkpoint name."""
    n = fpt.shape[0]
    s_f, s_pre, iv = _prefilter(sig, fs, fpt)
    Dx, lvl = _wavelet(s_f, fs)
    TPOS, RR, nxt = _tpos(Dx, lvl, fpt, fs, s_f.size, n)
    iso_raw = _isoline(Dx, fpt, fs, nxt, n)
    iso = _repair_isoline(iso_raw)
    T_type = _t_type(Dx, s_f, fpt, TPOS, lvl, fs, nxt, n)
    TPEAK = _tpeak(Dx, s_f, s_pre, fpt, TPOS, iso, iv, T_type, lvl, fs, RR, nxt, n)
    TON, TOFF = _delineate(Dx, s_f, s_pre, fpt, TPEAK, iso, iv, lvl, fs, nxt, n)
    return {
        "signal": s_f,
        "intervalSigmoid": iv,
        "Dx": Dx,
        "lvl": lvl,
        "TPOS_vector": TPOS,
        "isoPosition_raw": iso_raw,
        "isoPosition": iso,
        "T_type": T_type,
        "TPEAK_vector": TPEAK,
        "TON_vector": TON,
        "TOFF_vector": TOFF,
    }


@contextmanager
def _only(mod: Any, attr: str, value: Any) -> Iterator[None]:
    """Flip **one** replicated defect, not all of them.

    ``fidelity("fixed")`` turns every arm on at once, which is right for a user and wrong for
    a measurement: B11's ``- 1`` moves ``isoPosition`` on every lead, so a B13 blindness test
    run through the global flag reports B13 as *visible* when what actually moved was B11.
    Both of this module's `fixed`-mode tests were written that way first, and both were wrong.
    """
    old = getattr(mod, attr)
    setattr(mod, attr, value)
    try:
        yield
    finally:
        setattr(mod, attr, old)


def _exact(actual: Any, expected: Any) -> bool:
    a = np.asarray(actual, dtype=np.float64).ravel()
    b = np.asarray(expected, dtype=np.float64).ravel()
    return a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=True))


def _on_base(fpt_rows: list[list[int]]) -> tuple[np.ndarray, float, np.ndarray]:
    """The Group-C drive: the shared 20 kHz base signal, and an FPT built here as a literal.

    The Group-C branches (B13/B19, the degenerate-count and crash doors) are unreachable by any
    corpus record; their witnesses were hand-tuned FPTs laid over one shared 1 kHz base signal.
    That signal is :func:`tests._synth.base_ecg` -- regenerated from the committed submodule
    example, not a golden -- and the FPT is a five-to-six-row ``N x 13`` table small enough to
    inline. Every onset in column 4 (1-based) was *searched* for its wavelet-crossing effect;
    the numbers are load-bearing, not illustrative.
    """
    sig, fs = base_ecg()
    return sig, fs, np.asarray(fpt_rows, dtype=np.float64)


def _iso_pair(sig: np.ndarray, fs: float, fpt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(raw, repaired)`` isoline positions -- the isoline pipeline B13/B19 live in."""
    s_f, _s_pre, _iv = _prefilter(sig, fs, fpt)
    Dx, _lvl = _wavelet(s_f, fs)
    nxt = float(np.min(np.diff(fpt[:, 5])) * 1.9)
    raw = _isoline(Dx, fpt, fs, nxt, fpt.shape[0])
    return raw, _repair_isoline(raw)


# ======================================================================================
# 1. The checkpoint sweep -- Tier 2, all 1849 corpus lead-records.
# ======================================================================================


@pytest.mark.slow
@pytest.mark.skipif(not DEEP_RECORDS, reason="run `make goldens-deep`")
@pytest.mark.parametrize("record", DEEP_RECORDS)
def test_every_checkpoint_matches_on_every_corpus_lead(record: str) -> None:
    """Each of the 8 checkpoints, on every lead of every corpus record.

    The stage split exists for this test: when it fails, it names the *stage* that broke
    rather than handing back an FPT that is wrong for reasons unknown. `TPOS_vector` in
    particular has to be gated directly -- the +-40 ms refinement in ``_tpeak`` re-derives
    the peak from the original signal and would **launder** an upstream error (E21, which is
    exactly how a decimate bug survived Stage 4's FPT gate).
    """
    for lead in _leads(record):
        g = _load_ckpts(lead)
        if g is None:
            continue
        sig, fs, fpt = _inputs(g)
        got = _stages(sig, fs, fpt)
        who = f"{record}/{lead.name}"

        # See ATOL_T_CHAIN: the five-filter composition, and the only deviation in the stage.
        np.testing.assert_allclose(
            got["signal"],
            np.asarray(g["wavelet"]["signal"], dtype=np.float64).ravel(),
            rtol=1e-9,
            atol=ATOL_T_CHAIN,
            err_msg=f"signal {who}",
        )
        np.testing.assert_allclose(
            got["Dx"],
            np.asarray(g["wavelet"]["Dx"], dtype=np.float64),
            rtol=1e-9,
            atol=ATOL_T_CHAIN,
            err_msg=f"Dx {who}",
        )
        assert _exact(got["intervalSigmoid"], g["wavelet"]["intervalSigmoid"]), who
        assert int(got["lvl"]) == int(np.asarray(g["wavelet"]["lvl"]).ravel()[0]), who

        assert _exact(got["TPOS_vector"], g["tpos"]["TPOS_vector"]), f"TPOS {who}"
        assert _exact(got["isoPosition_raw"], g["isopos_raw"]["isoPosition"]), f"iso_raw {who}"
        assert _exact(got["isoPosition"], g["isopos"]["isoPosition"]), f"iso {who}"

        want_tt = float(np.asarray(g["ttype"]["T_type"]).ravel()[0])
        got_tt = got["T_type"]
        assert got_tt == want_tt or (np.isnan(got_tt) and np.isnan(want_tt)), f"T_type {who}"

        assert _exact(got["TPEAK_vector"], g["tpeak"]["TPEAK_vector"]), f"TPEAK {who}"
        assert _exact(got["TON_vector"], g["delineate"]["TON_vector"]), f"TON {who}"
        assert _exact(got["TOFF_vector"], g["delineate"]["TOFF_vector"]), f"TOFF {who}"

        out = T_Detection(sig, fs, fpt)
        want = np.asarray(g["exit"]["FPT"], dtype=np.float64)
        assert _exact(out[:, 8:12], want[:, 8:12]), f"FPT cols 9-12 {who}"


@pytest.mark.slow
@pytest.mark.skipif(not DEEP_RECORDS, reason="run `make goldens-deep`")
def test_the_sweep_really_covers_1849_lead_records() -> None:
    """A sweep that silently gated nothing would pass every test above.

    Stage 4 shipped two "deadline-bound" golden targets that had never executed (E20). A
    parametrized test over an empty list is green.
    """
    n = sum(1 for r in DEEP_RECORDS for lead in _leads(r) if _load_ckpts(lead) is not None)
    assert n == 1849, f"expected 1849 corpus lead-records, found {n}"


# ======================================================================================
# 2. Group C -- the branches no corpus record reaches.
# ======================================================================================


def test_b19_deletes_the_head_and_shifts_the_array_into_a_crash() -> None:
    """PARITY(B19): `:199` **deletes** ``isoPosition(1)`` instead of estimating it.

    The register has always said "shifts the array -> out-of-bounds later". Nothing had ever
    made MATLAB *do* it: the repair loop runs on **0 of 1849** corpus lead-records (``dIso``,
    which only exists inside it, is absent from every banked ``@isopos``). Stage 7 bought the
    observation before the licence expired.

    MATLAB, on this fixture: raw ``isoPosition`` has **4** entries with a NaN head; repaired
    has **3**; and MATLAB's ``T_Detection.m:308`` then throws ``MATLAB:badsubscript`` reaching
    for the fourth. The onsets 1200/1203 (column 4) were tuned to force the NaN head; the raw
    and repaired vectors below are MATLAB's, reproduced bit-for-bit by the port.
    """
    sig, fs, fpt = _on_base(
        [[0, 0, 0, 1200, 980, 1000, 1020, 1030, 0, 0, 0, 0, 0],
         [0, 0, 0, 1203, 3980, 4000, 4020, 4030, 0, 0, 0, 0, 0],
         [0, 0, 0, 6970, 6980, 7000, 7020, 7030, 0, 0, 0, 0, 0],
         [0, 0, 0, 9970, 9980, 10000, 10020, 10030, 0, 0, 0, 0, 0],
         [0, 0, 0, 12970, 12980, 13000, 13020, 13030, 0, 0, 0, 0, 0]]
    )  # fmt: skip
    raw = np.array([np.nan, 6966, 9968, 12941])  # MATLAB: NaN head, 4 entries
    rep = np.array([6966, 9968, 12941])  # MATLAB: deleted, not estimated -> 3 entries

    # The port must reproduce both halves: the deletion, and the crash it causes.
    got_raw, got_rep = _iso_pair(sig, fs, fpt)
    assert np.isnan(got_raw[0]), "the input no longer produces a NaN head -- retune it"
    assert _exact(got_raw, raw), "the raw isoPosition diverged"
    assert got_rep.size == got_raw.size - 1, "the port did not delete; B19 has changed"
    assert _exact(got_rep, rep), "the port did not shrink the array the way :199 does"

    # MATLAB threw MATLAB:badsubscript at T_Detection.m:308; the port reproduces the crash.
    with pytest.raises(MatlabIndexError) as exc:
        T_Detection(sig, fs, fpt)
    assert exc.value.identifier == "MATLAB:badsubscript"


def test_b19_interpolation_arm_and_the_only_dIso_ever_observed() -> None:
    """PARITY(B19), door 2: a NaN anywhere but the head reaches `:201-202`'s interpolation.

    ``dIso`` is assigned nowhere else in the function. It appears in **0 of the 1849** banked
    corpus lead-records, so this fixture is the only observation of B19's repair arithmetic
    that will ever exist -- MATLAB expires 2026-08-03.

    Getting here is harder than door 1, and the reason is worth keeping: a mid-array NaN
    needs ``find(zerocrossings)`` to be empty, which needs **no stale tail** from the previous
    beat -- so **B13 actively hides B19**. The onsets 4050/4054 (column 4) were searched for,
    not guessed. ``dIso`` -- the variable assigned only inside this repair arm -- is observed
    here and on **0 of 1849** corpus leads: this is the only witness of B19's arithmetic that
    will ever exist (MATLAB expires 2026-08-03). MATLAB measured ``dIso = 107``.
    """
    sig, fs, fpt = _on_base(
        [[0, 0, 0, 970, 980, 1000, 1020, 1030, 0, 0, 0, 0, 0],
         [0, 0, 0, 3970, 3980, 4000, 4020, 4030, 0, 0, 0, 0, 0],
         [0, 0, 0, 4050, 6980, 7000, 7020, 7030, 0, 0, 0, 0, 0],
         [0, 0, 0, 4054, 9980, 10000, 10020, 10030, 0, 0, 0, 0, 0],
         [0, 0, 0, 12970, 12980, 13000, 13020, 13030, 0, 0, 0, 0, 0],
         [0, 0, 0, 15970, 15980, 16000, 16020, 16030, 0, 0, 0, 0, 0]]
    )  # fmt: skip
    raw = np.array([3938, 4045, np.nan, 12941, 15967])  # MATLAB: NaN mid-array, not the head
    rep = np.array([3938, 4045, 4152, 12941, 15967])  # MATLAB: interpolated (4152), size kept

    got_raw, got_rep = _iso_pair(sig, fs, fpt)
    assert np.isnan(got_raw).any() and not np.isnan(got_raw[0]), "the NaN must be mid-array"
    assert got_rep.size == got_raw.size, "door 2 must not delete -- that is door 1"
    assert _exact(got_raw, raw)
    assert _exact(got_rep, rep), "the :201-202 interpolation diverged"

    out = T_Detection(sig, fs, fpt)
    want = np.array(
        [[1373, 1716, 1839, 1906], [4302, 4574, 4697, 4764], [7799, 8567, 8691, 8758],
         [10075, 10119, 10175, 10227], [13341, 13652, 13777, 13846],
         [16247, 16463, 16587, 16661]]
    )  # fmt: skip
    assert _exact(out[:, 8:12], want)


def test_b13_stale_tail_corrupts_the_isoline() -> None:
    """PARITY(B13): ``zerocrossings`` is never cleared, so a longer previous beat leaks.

    The proof is geometric, not statistical. Beat 4's onset window is ``[3500, 3516]``, and
    ``isoPosition(3)`` lands on **3517** -- one sample *past* the end of the window it was
    searched in. No crossing inside that window can produce it; only beat 3's leftover
    absolute positions can.

    It fires on **0 of 1849** corpus lead-records, and not by luck: `:67` low-passes at 20 Hz
    (capping crossing density at ~40/s) while ``Check_Small_RR`` floors RR at 250 ms, so over
    26,725 corpus beats the closest approach is **-54 samples**. The door is FPT column 4,
    which nothing upstream polices. Onsets 3500/3516 (column 4) put beat 4's window at
    ``[3500, 3516]``; MATLAB's ``isoPosition(3)`` lands on **3517**, one past it.
    """
    sig, fs, fpt = _on_base(
        [[0, 0, 0, 970, 980, 1000, 1020, 1030, 0, 0, 0, 0, 0],
         [0, 0, 0, 1000, 3980, 4000, 4020, 4030, 0, 0, 0, 0, 0],
         [0, 0, 0, 3500, 6980, 7000, 7020, 7030, 0, 0, 0, 0, 0],
         [0, 0, 0, 3516, 9980, 10000, 10020, 10030, 0, 0, 0, 0, 0],
         [0, 0, 0, 12970, 12980, 13000, 13020, 13030, 0, 0, 0, 0, 0]]
    )  # fmt: skip
    want = np.array([990, 3327, 3517, 12941])  # MATLAB: isoPosition(3)=3517 is past its window

    got, _rep = _iso_pair(sig, fs, fpt)
    assert _exact(got, want), "the stale tail did not reproduce"

    # The input must still be reaching the bug, not merely passing.
    win_lo, win_hi = fpt[2, 3], fpt[3, 3]
    assert not (win_lo <= want[2] <= win_hi), (
        f"isoPosition(3)={want[2]} is inside its own window [{win_lo},{win_hi}] -- "
        "the stale tail no longer wins and this input has stopped testing B13"
    )


def test_b13_second_face_equal_onsets_throw_undefined() -> None:
    """PARITY(B13): equal consecutive QRS onsets make the inner loop ``1:0``.

    ``zerocrossings`` is then never assigned at all, and `:178`'s ``find`` hits an undefined
    variable. Same defect as the stale tail -- the variable is loop-carried -- but on the
    first isoline iteration there is nothing to inherit, so instead of corrupting the answer
    it throws. Unregistered before Stage 7. Rows 1 and 2 share QRS onset 1970 (column 4);
    MATLAB throws ``MATLAB:UndefinedFunction`` at ``T_Detection.m:178``.
    """
    sig, fs, fpt = _on_base(
        [[0, 0, 0, 1970, 1980, 2000, 2020, 2030, 0, 0, 0, 0, 0],
         [0, 0, 0, 1970, 3980, 4000, 4020, 4030, 0, 0, 0, 0, 0],
         [0, 0, 0, 5970, 5980, 6000, 6020, 6030, 0, 0, 0, 0, 0],
         [0, 0, 0, 7970, 7980, 8000, 8020, 8030, 0, 0, 0, 0, 0]]
    )  # fmt: skip
    with pytest.raises(MatlabUndefinedError) as exc:
        T_Detection(sig, fs, fpt)
    assert exc.value.identifier == "MATLAB:UndefinedFunction"


# MATLAB's throw line (``T_Detection.m``) and the QRS-onset column-4 row that reaches it.
_CRASH_ROWS: dict[str, list[list[int]]] = {
    # `:151` -- QRS onset 100, inside the first 0.5 s after a pause.
    "half_second_window": [
        [0, 0, 0, 970, 980, 1000, 1020, 1030, 0, 0, 0, 0, 0],
        [0, 0, 0, 100, 4980, 5000, 5020, 5030, 0, 0, 0, 0, 0],
        [0, 0, 0, 6970, 6980, 7000, 7020, 7030, 0, 0, 0, 0, 0],
        [0, 0, 0, 8970, 8980, 9000, 9020, 9030, 0, 0, 0, 0, 0],
        [0, 0, 0, 10970, 10980, 11000, 11020, 11030, 0, 0, 0, 0, 0],
    ],
    "one_beat": [[0, 0, 0, 4970, 4980, 5000, 5020, 5030, 0, 0, 0, 0, 0]],  # `:212`
    "nbeats2": [  # `:212`
        [0, 0, 0, 970, 980, 1000, 1020, 1030, 0, 0, 0, 0, 0],
        [0, 0, 0, 1970, 1980, 2000, 2020, 2030, 0, 0, 0, 0, 0],
    ],
}


@pytest.mark.parametrize("probe", list(_CRASH_ROWS))
def test_the_unregistered_crash_paths(probe: str) -> None:
    """Three throws that were not in the register until Stage 7 went looking.

    * ``:151`` -- the guard asks "is there a full **second** before this beat?" and its fallback
      then takes **half** a second without re-asking. A QRS onset inside the first 0.5 s after
      a pause indexes ``Dx`` from a non-positive row.
    * ``:212`` -- ``diff`` of a scalar is **0x0**, so ``X = [RR(1:end-1), RR(2:end)]`` comes out
      ``1x0``: it has no column 1, and ``X(index,1)`` throws. A single-beat FPT (and a
      two-beat one) dies here. Nothing upstream pre-empts it, unlike B41.

    Each is reachable through ``Annotate_ECG_Multi(..., 'T')`` with a caller-supplied FPT; MATLAB
    throws ``MATLAB:badsubscript`` and the port reproduces it.
    """
    sig, fs, fpt = _on_base(_CRASH_ROWS[probe])
    with pytest.raises(MatlabIndexError) as exc:
        T_Detection(sig, fs, fpt)
    assert exc.value.identifier == "MATLAB:badsubscript"


# The exit T-columns (9-12) and T_type MATLAB produced per beat count, reproduced by the port.
_DEGENERATE: dict[int, tuple[list[list[int]], bool]] = {
    # n -> (exit columns 9-12, T_type is NaN)
    3: ([[1119, 1208, 1347, 1401], [2066, 2102, 2255, 2306], [3049, 3067, 3293, 3343]], True),
    4: ([[1119, 1208, 1347, 1401], [2066, 2102, 2255, 2306], [3049, 3067, 3293, 3343],
         [4071, 4112, 4257, 4391]], True),
    5: ([[1280, 1529, 1621, 1696], [2162, 2294, 2419, 2483], [3236, 3441, 3564, 3631],
         [4047, 4063, 4133, 4197], [5044, 5057, 5265, 5329]], False),
}  # fmt: skip


@pytest.mark.parametrize("n", [3, 4, 5])
def test_degenerate_beat_counts(n: int) -> None:
    """3- and 4-beat FPTs give ``T_type = NaN`` -- through *different* doors -- and 5 does not.

    n=3 empties ``Ind_QRS_normal`` via the author's `:218` fallback (``2:1:size(X,1)`` is
    ``2:1:1``); n=4 empties it via the `:220` trim. Both then reach B23. n=5 is the first count
    that survives, which is what makes this a real boundary rather than an assertion about
    small numbers.
    """
    rows = [
        [0, 0, 0, 970 + k * 1000, 980 + k * 1000, 1000 + k * 1000,
         1020 + k * 1000, 1030 + k * 1000, 0, 0, 0, 0, 0]
        for k in range(n)
    ]  # fmt: skip
    sig, fs, fpt = _on_base(rows)
    out = T_Detection(sig, fs, fpt)
    want_cols, tt_is_nan = _DEGENERATE[n]
    assert _exact(out[:, 8:12], np.array(want_cols))

    _s_f, _s_pre, _iv = _prefilter(sig, fs, fpt)
    Dx, lvl = _wavelet(_s_f, fs)
    TPOS, _RR, nxt = _tpos(Dx, lvl, fpt, fs, _s_f.size, n)
    got_tt = _t_type(Dx, _s_f, fpt, TPOS, lvl, fs, nxt, n)
    if tt_is_nan:
        assert np.isnan(got_tt), f"the port no longer produces NaN T_type at n={n}"
    else:
        assert not np.isnan(got_tt), "n=5 should survive the trim"


@pytest.mark.parametrize(
    "key", ["b15_fs200_crash", "t_negative_cascade_branch5", "b23_check_t_wave_guard_noop"]
)
def test_the_oracle_invisible_branches_are_recorded(key: str) -> None:
    """Three T_Detection facts that no committed test can execute -- recorded, not evaporated.

    Their MATLAB witnesses lived in ``goldens/stage7`` and were deleted in R3c; each needs an
    input the surviving R0 oracle cannot supply, so the finding is preserved in
    ``register.toml`` rather than left as a green test that would silently stop covering it:

    * ``b15_fs200_crash`` -- B15's hardcoded ``Dx(...,5)`` (``T_Detection.m:478``,
      ``_b15_column`` here) is out of bounds only when the wavelet level drops below 5, i.e. at
      ``fs < 224``. The oracle's lowest rate is 250 Hz, so neither the crash (bundled record
      lead I at fs=200) nor its negative control (lead aVL, which does **not** throw -- proving
      the port is not an unconditional sub-224 raise) can be driven. The register's
      "crashes for fs < 224" is itself an over-claim: 9 of 12 leads throw, aVL/V2/V3 do not.
    * ``t_negative_cascade_branch5`` -- ``_cascade_negative``'s branch 5 (the "dead,
      symmetrically" ``pos_pos[-1]`` return) is reached by **0 of 8** oracle records; only
      ``qtdb__sel104`` lead 01 (a non-oracle record) ever did.
    * ``b23_check_t_wave_guard_noop`` -- borrowing ``Check_T_Wave``'s ``isempty(MP_plus)`` guard
      as the B23 fix is a no-op: on all 178 NaN leads ``MP`` is 0x2, so the guard's own
      ``median(MP(:,1))`` fallback is NaN again (a 4th unreachable block). The real door is the
      ``length(Ind_QRS_normal) < 2`` test *before* the ``:220`` trim -- what ``fixed`` repairs.
    """
    assert register()["coverage"].get(key) == "uncovered-but-documented", (
        f"register.toml no longer records {key!r} -- the finding lost its only home"
    )


def test_the_stage7_fixtures_are_the_only_thing_that_reaches_these_branches() -> None:
    """The claim the whole of Group C rests on: the corpus cannot see B13 or B19.

    If this ever fails it is *good* news -- a corpus record now reaches the branch, the
    synthetic is no longer the only witness, and the sweep became a real gate. Until then,
    these two bugs are validated by MATLAB fixtures and by nothing else.
    """
    if not DEEP_RECORDS:
        pytest.skip("run `make goldens-deep`")
    n_iso_nan = 0
    n_dIso = 0
    n = 0
    for rec in DEEP_RECORDS:
        for lead in _leads(rec):
            d = lead / "T_Detection"
            f = d / "T_Detection__isopos.npz"
            if not f.exists():
                continue
            n += 1
            g = np.load(f)
            if "dIso" in g.files:
                n_dIso += 1
            raw = np.load(d / "T_Detection__isopos_raw.npz")["isoPosition"]
            if np.isnan(np.asarray(raw, dtype=np.float64)).any():
                n_iso_nan += 1
    assert n == 1849
    assert n_dIso == 0, f"B19's repair loop now runs on {n_dIso} leads -- promote it to a gate"
    assert n_iso_nan == 0, f"{n_iso_nan} leads now produce a NaN isoPosition"


# ======================================================================================
# 3. The `fixed`-mode gate -- it has no goldens, so it needs its own.
# ======================================================================================


@pytest.mark.slow
@pytest.mark.skipif(not DEEP_RECORDS, reason="run `make goldens-deep`")
def test_each_fixed_arm_moves_at_least_one_lead() -> None:
    """`fixed` mode has no goldens and never can -- so pin what each arm actually *does*.

    The counts are the point. A `fixed` arm that changes nothing is not a fix, it is a
    comment -- the cautionary tale is B23's ``Check_T_Wave`` guard borrow, a no-op recorded in
    ``register.toml`` (``b23_check_t_wave_guard_noop``, see
    :func:`test_the_oracle_invisible_branches_are_recorded`).
    """
    moved = dict.fromkeys(("B9", "B11", "B15", "B23"), 0)
    n = 0
    for rec in DEEP_RECORDS:
        for lead in _leads(rec):
            g = _load_ckpts(lead)
            if g is None:
                continue
            n += 1
            sig, fs, fpt = _inputs(g)
            strict = _stages(sig, fs, fpt)
            for bug, (attr, value) in {
                "B9": ("_b9_use_selection", lambda: True),
                "B11": ("_b11_off", lambda: 1),
                "B15": ("_b15_column", lambda lvl: lvl),
                "B23": ("_b23_test_after_trim", lambda: True),
            }.items():
                with _only(t_detection, attr, value):
                    fx = _stages(sig, fs, fpt)
                same_tt = strict["T_type"] == fx["T_type"] or (
                    np.isnan(strict["T_type"]) and np.isnan(fx["T_type"])
                )
                if not (
                    same_tt
                    and _exact(strict["isoPosition"], fx["isoPosition"])
                    and _exact(strict["TPEAK_vector"], fx["TPEAK_vector"])
                    and _exact(strict["TON_vector"], fx["TON_vector"])
                    and _exact(strict["TOFF_vector"], fx["TOFF_vector"])
                ):
                    moved[bug] += 1

    assert n == 1849
    # Every count pinned, because "it moved something" is not the claim -- "it moved exactly
    # the leads the bug is on" is. B23's arm moved **180** the first time it was written,
    # against a measured NaN count of 178: the fix was also rewriting 2 leads on which B23
    # never fires. Gate C found that; a `> 0` assertion never would have.
    assert moved["B23"] == 178, f"B23 moved {moved['B23']}, expected exactly the 178 NaN leads"
    assert moved["B15"] == 103, f"B15 moved {moved['B15']}, expected 103"
    assert moved["B11"] == 1849, f"B11 moved {moved['B11']}, expected every lead"
    assert moved["B9"] == 122, f"B9 moved {moved['B9']}, expected 122"


@pytest.mark.slow
@pytest.mark.skipif(not DEEP_RECORDS, reason="run `make goldens-deep`")
def test_fixed_mode_never_raises_on_the_corpus() -> None:
    """`fixed` changes control flow (B23 reroutes the polarity vote, B11 moves every index).

    Nothing validates its *values*, so at minimum it must not blow up.
    """
    for rec in DEEP_RECORDS[:40]:  # a sample: the full 1849 is covered by the arm test above
        for lead in _leads(rec):
            g = _load_ckpts(lead)
            if g is None:
                continue
            sig, fs, fpt = _inputs(g)
            with fidelity("fixed"):
                out = T_Detection(sig, fs, fpt)
            assert out.shape == fpt.shape


# ======================================================================================
# 4. Tripwires -- the invariants that keep `:326`/`:365` dead.
# ======================================================================================


def test_the_two_prunes_share_a_bound() -> None:
    """`:290-294` deletes from ``I_ext_pos`` and ``I_ext_neg`` with the **same** bound.

    That is the entire reason `:326`'s unguarded ``pos_neg(end)`` is dead code. Between any
    two maxima ``findpeaks`` reports there is a reported minimum strictly between them, so
    ``|I_ext_pos| >= 2`` forces ``|I_ext_neg| >= 1`` -- *provided* a prune that keeps two
    maxima also keeps the valley between them, which it does only because both lists are cut
    at one bound.

    Give the two prunes different bounds and the crash becomes live. This test reads the
    source, because that is the only place the invariant is expressed.
    """
    src = Path("src/ecgdeli/_matlab/processing/t_detection.py").read_text()
    assert "I_ext_pos = I_ext_pos[~(I_ext_pos + tpos - L_width - b11 > bound)]" in src
    assert "I_ext_neg = I_ext_neg[~(I_ext_neg + tpos - L_width - b11 > bound)]" in src
    assert src.count("bound = ") == 2, (
        "the two prunes no longer share one `bound` -- `:326` may now dereference an empty "
        "pos_neg. Re-read _tpeak's docstring before changing this."
    )
    # And they must share the B11 offset too: correcting one list's indices but not the
    # other's would shift them relative to the same bound, which breaks the interleaving
    # argument just as surely as two different bounds would.
    assert src.count("b11 = _b11_off()") == 1


def test_mfindpeaks_keeps_matlabs_plateau_rule() -> None:
    """The interleaving argument needs MATLAB's plateau semantics, not a naive peak-finder.

    ``diff(sign(diff(x)))`` reports a flat peak **zero** times. On quantised data that can
    produce two maxima and *no* minimum between them -- and then `:326` dereferences an empty
    ``pos_neg`` and the dead branch is suddenly a live IndexError.
    """
    from ecgdeli.compat import mfindpeaks

    x = np.array([0.0, 1.0, 0.0, 0.0, 1.0, 0.0])
    _, up = mfindpeaks(x)
    _, down = mfindpeaks(-x)
    assert up.size == 2, "two maxima expected"
    assert down.size >= 1, (
        "no minimum between two maxima -- the plateau rule broke, and `:326` is now reachable"
    )
    assert down[0] == 3, "MATLAB reports a plateau's FIRST index"


def test_dx_is_nan_free() -> None:
    """`_wavelet` asserts it, because a NaN in ``Dx`` also breaks the interleaving argument.

    ``[0 1 0 NaN 0 1 0]`` has two peaks and no valley under both MATLAB and SciPy.
    """
    from ecgdeli._matlab.processing.t_detection import _wavelet as w

    sig, fs, fpt = _on_base(
        [[0, 0, 0, 970 + k * 1000, 980 + k * 1000, 1000 + k * 1000,
          1020 + k * 1000, 1030 + k * 1000, 0, 0, 0, 0, 0]
         for k in range(5)]
    )  # fmt: skip
    s_f, _s, _i = _prefilter(sig, fs, fpt)
    Dx, _lvl = w(s_f, fs)
    assert np.isfinite(Dx).all()


# ======================================================================================
# 6. Tier 1 -- real oracle leads (structural + self-pin), and the end-to-end path.
# ======================================================================================


# Real oracle leads spanning the committed rates. T_Detection needs an input FPT; the pipeline
# builds it with QRS_Detection, so drive it the same way (self-detected FPT).
_TIER1_RECORDS = ["qtdb__sel100", "incartdb__I01", "mitdb__106", "ludb__data_1"]  # 250/257/360/500


def _qrst_fpt(x: np.ndarray, fs: float) -> np.ndarray:
    """The per-lead QRS FPT the T detector consumes, exactly as ``annotate`` builds it."""
    return QRS_Detection(x, fs)


@pytest.mark.parametrize("record", _TIER1_RECORDS)
def test_tier1_real_leads_are_well_formed(record: str) -> None:
    """Real leads at 250 / 257 / 360 / 500 Hz, committed, running in CI on every push.

    Off the frozen-vector net (that is ``test_regression``'s job) and onto a structural
    contract: on every lead with enough beats, ``T_Detection`` fills the four T columns (9-12)
    inside the signal and leaves the eight QRS columns untouched. It exercises the wavelet, the
    polarity vote, the peak refinement and the delineation transitively, across all the
    committed rates. (This no longer reaches ``_cascade_negative`` branch 5 -- recorded as
    ``t_negative_cascade_branch5`` in ``register.toml``; no oracle lead does.)
    """
    sig, fs = real_ecg(record)
    checked = 0
    for lead in range(sig.shape[1]):
        x = sig[:, lead]
        fpt = _qrst_fpt(x, fs)
        if fpt.shape[0] < 3:
            continue
        out = T_Detection(x, fs, fpt)
        assert out.shape == fpt.shape, f"{record} lead {lead}: row count changed"
        tcols = out[:, 8:12]
        assert np.count_nonzero(tcols) > 0, f"{record} lead {lead}: no T columns filled"
        # Non-negative and finite; the final beat's T offset may extrapolate a little past the
        # record end (T_Detection does not clip, unlike Check_T_Wave), so allow ~1 s of overrun
        # -- enough to tolerate the edge, tight enough to catch a sign flip or gross overflow.
        assert np.all(np.isfinite(tcols)), f"{record} lead {lead}: non-finite T position"
        assert np.all(tcols >= 0) and np.all(tcols <= x.size + fs), "T positions out of range"
        np.testing.assert_array_equal(out[:, :8], fpt[:, :8], err_msg="QRS columns moved")
        checked += 1
    assert checked > 0, f"{record}: no lead had enough beats to test"


def test_tier1_matches_its_frozen_output_on_one_lead() -> None:
    """The regression pin. Captured from the current validated core on LUDB data_1 lead 1; the
    frozen-vector guard on the committed T-detection path now that MATLAB is gone.
    """
    sig, fs = real_ecg("ludb__data_1")
    x = sig[:, 0]
    out = T_Detection(x, fs, _qrst_fpt(x, fs))
    want = np.array(
        [[110, 180, 264, 298], [734, 773, 842, 878], [1415, 1456, 1523, 1559],
         [2072, 2112, 2179, 2213], [2715, 2754, 2822, 2858], [3387, 3427, 3494, 3528],
         [4041, 4080, 4148, 4183]]
    )  # fmt: skip
    np.testing.assert_array_equal(out[:, 8:12].astype(int), want)


def test_t_detection_writes_only_columns_9_to_12() -> None:
    """The invariant the whole Tier-2 sweep rests on.

    The 1849-lead sweep reconstructs MATLAB's input FPT from the ``@exit`` checkpoint by zeroing
    columns 9-12 (:func:`_inputs`). That is only exact if ``T_Detection`` touches nothing else
    and never changes the row count. If this fails, the sweep is measuring the wrong thing.
    """
    sig, fs = real_ecg("ludb__data_1")
    x = sig[:, 0]
    fpt = _qrst_fpt(x, fs)
    out = T_Detection(x, fs, fpt)
    assert out.shape == fpt.shape
    untouched = [0, 1, 2, 3, 4, 5, 6, 7, 12]
    np.testing.assert_array_equal(out[:, untouched], fpt[:, untouched])


@pytest.mark.parametrize("record", ["edb__e0103", "mitdb__106"])  # 2-lead, 250 / 360 Hz
def test_annotate_ecg_multi_qrst_end_to_end(record: str) -> None:
    """``Annotate_ECG_Multi(..., 'QRST')`` -- both outputs, on 2-lead records that disagree.

    E24: a clean 12-lead record cannot see B35 (every lead sees every beat, so the fabricated
    cross-channel median row never fires). The 2-lead records are where leads genuinely
    disagree -- and on this path ``Sync_Beats`` runs **twice**, before and after
    ``T_Detection``, so a fabricated row is fed to the T detector on one lead and not another.

    The *numeric* parity of this path is gated by ``test_regression`` (``characterize`` runs
    ``annotate(waves="all")``, a superset of ``"QRST"``, per-lead + consensus, both modes, on
    these same committed records) and cross-checked against MATLAB in
    ``test_regression::test_r0b_matlab_ground_truth``. Here we keep the E24 structural
    contract and one frozen self-pin on ``edb__e0103``.
    """
    sig, fs = real_ecg(record)
    mc, cell = Annotate_ECG_Multi(sig, fs, "QRST")

    assert len(cell) == sig.shape[1]
    assert mc.shape[1] == 13
    for k, lead_fpt in enumerate(cell):
        assert lead_fpt.shape[1] == 13, f"{record}: lead {k} FPT is not N x 13"
    assert np.count_nonzero(mc[:, 8:12]) > 0, f"{record}: consensus T columns empty"

    if record == "edb__e0103":
        want = np.array(
            [[81, 93, 116, 133], [300, 311, 334, 357], [529, 538, 568, 596], [780, 789, 819, 835],
             [1034, 1043, 1068, 1097], [1282, 1292, 1322, 1339], [1530, 1541, 1565, 1581],
             [1787, 1795, 1824, 1842], [2048, 2058, 2082, 2099], [2295, 2305, 2329, 2351]]
        )  # fmt: skip
        np.testing.assert_array_equal(mc[:, 8:12].astype(int), want)
