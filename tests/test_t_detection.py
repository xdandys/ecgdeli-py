"""Stage 7 -- ``T_Detection``.

The gate has six parts, and only the first is the one the PORTING-PLAN originally asked for.

1. **The checkpoint sweep.** All 1849 corpus lead-records x 8 checkpoints, fed MATLAB's own
   ``signal_prefiltered`` and the input FPT reconstructed from ``@exit``. Integer vectors
   exact; floats at the project tolerance.
2. **Group C** -- the branches no corpus record reaches. B13 and B19 run on **0 of 1849**
   leads; both crash paths and all three degenerate-FPT doors run on none either. Every one
   of them has a MATLAB fixture, and every fixture asserts it *took the branch it was
   written for*.
3. **The `fixed`-mode gate.** ``fixed`` has no goldens and never will, so it gets its own
   test: each arm must move at least one lead, with the count pinned. B23's *obvious* fix
   moves zero -- see :func:`test_the_check_t_wave_guard_is_a_no_op`, which is the reason
   this test exists at all.
4. **The blindness tests.** What the cheap gate *cannot* see (E29).
5. **The tripwires.** Three invariants that keep `:326`/`:365`'s unguarded ``pos_neg(end)``
   dead. Break any one and dead code becomes a live IndexError.
6. **The end-to-end path**, ``Annotate_ECG_Multi(..., 'QRST')``.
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
from ecgdeli._matlab.processing import Annotate_ECG_Multi, t_detection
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
from tests.conftest import GOLDEN_DIR, GOLDEN_FULL_DIR

STAGE7 = GOLDEN_DIR / "stage7"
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


def _fix(name: str) -> dict[str, Any]:
    """A Stage-7 fixture, with its shared base signal spliced back in (see `signal_ref`)."""
    g = dict(np.load(STAGE7 / f"{name}.npz"))
    if "signal_ref" in g:
        ref = str(np.asarray(g["signal_ref"]).ravel()[0])
        g["signal"] = np.load(STAGE7 / f"{ref}.npz")["signal"]
    return g


def _sig_fs_fpt(g: dict[str, Any]) -> tuple[np.ndarray, float, np.ndarray]:
    return (
        np.asarray(g["signal"], dtype=np.float64).ravel(),
        float(np.asarray(g["fs"]).ravel()[0]),
        np.asarray(g["FPT"], dtype=np.float64),
    )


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
    has **3**; and `:308` then throws ``MATLAB:badsubscript`` reaching for the fourth.
    """
    g = _fix("synth__b19_delete_first")
    sig, fs, fpt = _sig_fs_fpt(g)

    raw = np.asarray(g["b19_first__isopos_raw__isoPosition"], dtype=np.float64).ravel()
    rep = np.asarray(g["b19_first__isopos__isoPosition"], dtype=np.float64).ravel()
    assert np.isnan(raw[0]), "the fixture no longer produces a NaN head -- retune it"
    assert rep.size == raw.size - 1, "MATLAB did not delete; B19 has changed"

    # The port must reproduce both halves: the deletion, and the crash it causes.
    s_f, _s_pre, _iv = _prefilter(sig, fs, fpt)
    Dx, _lvl = _wavelet(s_f, fs)
    nxt = float(np.min(np.diff(fpt[:, 5])) * 1.9)
    got_raw = _isoline(Dx, fpt, fs, nxt, fpt.shape[0])
    assert _exact(got_raw, raw), "the raw isoPosition diverged"
    got_rep = _repair_isoline(got_raw)
    assert _exact(got_rep, rep), "the port did not shrink the array the way :199 does"

    assert bool(np.asarray(g["b19_first__threw"]).ravel()[0]), "MATLAB did not throw"
    want_line = int(np.asarray(g["b19_first__stack_line_pristine"]).ravel()[0])
    assert want_line == 308, f"the golden says the throw moved to :{want_line}; re-read the source"
    with pytest.raises(MatlabIndexError) as exc:
        T_Detection(sig, fs, fpt)
    assert exc.value.identifier == str(np.asarray(g["b19_first__identifier"]).ravel()[0])


def test_b19_interpolation_arm_and_the_only_dIso_ever_observed() -> None:
    """PARITY(B19), door 2: a NaN anywhere but the head reaches `:201-202`'s interpolation.

    ``dIso`` is assigned nowhere else in the function. It appears in **0 of the 1849** banked
    corpus lead-records, so this fixture is the only observation of B19's repair arithmetic
    that will ever exist -- MATLAB expires 2026-08-03.

    Getting here is harder than door 1, and the reason is worth keeping: a mid-array NaN
    needs ``find(zerocrossings)`` to be empty, which needs **no stale tail** from the previous
    beat -- so **B13 actively hides B19**. The fixture was searched for, not guessed.
    """
    g = _fix("synth__b19_interpolate")
    sig, fs, fpt = _sig_fs_fpt(g)

    assert "b19_mid__isopos__dIso" in g, (
        "dIso is absent -- the repair loop did not run and the fixture proves nothing"
    )
    raw = np.asarray(g["b19_mid__isopos_raw__isoPosition"], dtype=np.float64).ravel()
    rep = np.asarray(g["b19_mid__isopos__isoPosition"], dtype=np.float64).ravel()
    assert np.isnan(raw).any() and not np.isnan(raw[0]), "the NaN must be mid-array, not the head"
    assert rep.size == raw.size, "door 2 must not delete -- that is door 1"

    s_f, _s_pre, _iv = _prefilter(sig, fs, fpt)
    Dx, _lvl = _wavelet(s_f, fs)
    nxt = float(np.min(np.diff(fpt[:, 5])) * 1.9)
    got_raw = _isoline(Dx, fpt, fs, nxt, fpt.shape[0])
    assert _exact(got_raw, raw)
    assert _exact(_repair_isoline(got_raw), rep), "the :201-202 interpolation diverged"

    out = T_Detection(sig, fs, fpt)
    assert _exact(out[:, 8:12], np.asarray(g["b19_mid__FPT"], dtype=np.float64)[:, 8:12])


def test_b13_stale_tail_corrupts_the_isoline() -> None:
    """PARITY(B13): ``zerocrossings`` is never cleared, so a longer previous beat leaks.

    The proof is geometric, not statistical. Beat 4's onset window is ``[3500, 3516]``, and
    ``isoPosition(3)`` lands on **3517** -- one sample *past* the end of the window it was
    searched in. No crossing inside that window can produce it; only beat 3's leftover
    absolute positions can.

    It fires on **0 of 1849** corpus lead-records, and not by luck: `:67` low-passes at 20 Hz
    (capping crossing density at ~40/s) while ``Check_Small_RR`` floors RR at 250 ms, so over
    26,725 corpus beats the closest approach is **-54 samples**. The door is FPT column 4,
    which nothing upstream polices.
    """
    g = _fix("synth__b13_stale_tail")
    sig, fs, fpt = _sig_fs_fpt(g)
    want = np.asarray(g["b13__isopos_raw__isoPosition"], dtype=np.float64).ravel()

    s_f, _s_pre, _iv = _prefilter(sig, fs, fpt)
    Dx, _lvl = _wavelet(s_f, fs)
    nxt = float(np.min(np.diff(fpt[:, 5])) * 1.9)
    got = _isoline(Dx, fpt, fs, nxt, fpt.shape[0])
    assert _exact(got, want), "the stale tail did not reproduce"

    # The fixture must still be reaching the bug, not merely passing.
    win_lo, win_hi = fpt[2, 3], fpt[3, 3]
    assert not (win_lo <= want[2] <= win_hi), (
        f"isoPosition(3)={want[2]} is inside its own window [{win_lo},{win_hi}] -- "
        "the stale tail no longer wins and this fixture has stopped testing B13"
    )

    # `fixed` clears the vector per beat, which is what `:182` already does for `diffiso`.
    #
    # It returns **NaN** here, and that is the correct answer, not a second bug: with the
    # stale tail gone, beat 4's 16-sample window genuinely contains no sign change, so there
    # is no crossing to report. The defect was never "the isoline is one sample off" -- it is
    # that MATLAB reports a sample from the *previous* beat's window as a crossing found in
    # this one. An honest NaN and a fabricated 3517 are different kinds of answer.
    with fidelity("fixed"):
        repaired = _isoline(Dx, fpt, fs, nxt, fpt.shape[0])
    assert not _exact(repaired, want), "the `fixed` arm changed nothing -- it is not a fix"
    assert np.isnan(repaired[2]) or win_lo <= repaired[2] <= win_hi, (
        f"the fix returned {repaired[2]}, which is still outside the search window "
        f"[{win_lo},{win_hi}] -- the stale tail is still leaking"
    )


def test_b13_second_face_equal_onsets_throw_undefined() -> None:
    """PARITY(B13): equal consecutive QRS onsets make the inner loop ``1:0``.

    ``zerocrossings`` is then never assigned at all, and `:178`'s ``find`` hits an undefined
    variable. Same defect as the stale tail -- the variable is loop-carried -- but on the
    first isoline iteration there is nothing to inherit, so instead of corrupting the answer
    it throws. Unregistered before Stage 7.
    """
    g = _fix("crash__equal_onsets")
    sig, fs, fpt = _sig_fs_fpt(g)
    assert bool(np.asarray(g["equal_onsets__threw"]).ravel()[0])
    assert str(np.asarray(g["equal_onsets__identifier"]).ravel()[0]) == "MATLAB:UndefinedFunction"
    assert int(np.asarray(g["equal_onsets__stack_line_pristine"]).ravel()[0]) == 178

    with pytest.raises(MatlabUndefinedError) as exc:
        T_Detection(sig, fs, fpt)
    assert exc.value.identifier == "MATLAB:UndefinedFunction"


@pytest.mark.parametrize(
    ("name", "probe", "line"),
    [
        ("crash__half_second_window", "half_second_window", 151),
        ("crash__one_beat", "one_beat", 212),
        ("synth__nbeats2", "run", 212),
    ],
)
def test_the_unregistered_crash_paths(name: str, probe: str, line: int) -> None:
    """Three throws that were not in the register until Stage 7 went looking.

    * `:151` -- the guard asks "is there a full **second** before this beat?" and its fallback
      then takes **half** a second without re-asking. A QRS onset inside the first 0.5 s after
      a pause indexes ``Dx`` from a non-positive row.
    * `:212` -- ``diff`` of a scalar is **0x0**, so ``X = [RR(1:end-1), RR(2:end)]`` comes out
      ``1x0``: it has no column 1, and ``X(index,1)`` throws. A single-beat FPT (and a
      two-beat one) dies here. Nothing upstream pre-empts it, unlike B41.

    Each is reachable through ``Annotate_ECG_Multi(..., 'T')`` with a caller-supplied FPT.
    """
    g = _fix(name)
    sig, fs, fpt = _sig_fs_fpt(g)
    assert bool(np.asarray(g[f"{probe}__threw"]).ravel()[0]), "MATLAB did not throw"
    got_line = int(np.asarray(g[f"{probe}__stack_line_pristine"]).ravel()[0])
    assert got_line == line, f"the golden says the throw moved to :{got_line}"

    with pytest.raises(MatlabIndexError) as exc:
        T_Detection(sig, fs, fpt)
    assert exc.value.identifier == str(np.asarray(g[f"{probe}__identifier"]).ravel()[0])


@pytest.mark.parametrize("n", [3, 4, 5])
def test_degenerate_beat_counts(n: int) -> None:
    """3- and 4-beat FPTs give ``T_type = NaN`` -- through *different* doors -- and 5 does not.

    n=3 empties ``Ind_QRS_normal`` via the author's `:218` fallback (``2:1:size(X,1)`` is
    ``2:1:1``); n=4 empties it via the `:220` trim. Both then reach B23. n=5 is the first count
    that survives, which is what makes this a real boundary rather than an assertion about
    small numbers.
    """
    g = _fix(f"synth__nbeats{n}")
    sig, fs, fpt = _sig_fs_fpt(g)
    out = T_Detection(sig, fs, fpt)
    assert _exact(out[:, 8:12], np.asarray(g["run__FPT"], dtype=np.float64)[:, 8:12])

    want_tt = np.asarray(g["run__ttype__T_type"]).ravel()[0]
    if n < 5:
        assert np.isnan(want_tt), f"MATLAB no longer produces NaN at n={n}"
    else:
        assert not np.isnan(want_tt), "n=5 should survive the trim"


@pytest.mark.parametrize(("lead", "throws"), [("I", True), ("aVL", False)])
def test_b15_is_not_simply_a_low_samplerate_crash(lead: str, throws: bool) -> None:
    """PARITY(B15), and the register is **wrong** about it.

    "Crashes for fs < 224 Hz" is an over-claim. `:478`'s hardcoded ``Dx(...,5)`` sits behind a
    short-circuit chain -- ``length(loco_on_lvl) > 1 && signal(TPEAK) < iso && ...`` -- so the
    out-of-bounds column is only ever *read* when some beat has more than one WT on-peak and a
    T peak below the isoline.

    Measured at fs = 200 on the bundled record: **9 of 12 leads throw; aVL, V2 and V3 do
    not.** A 12-second slice of lead I does not throw either. So a port that raises
    unconditionally below 224 Hz is wrong, and only the negative control can catch that --
    which is why ``aVL`` is a parameter here and not a footnote.
    """
    g = _fix(f"crash__b15_fs200_{lead}")
    sig, fs, fpt = _sig_fs_fpt(g)
    assert fs == 200
    assert bool(np.asarray(g["b15__threw"]).ravel()[0]) is throws

    if throws:
        assert int(np.asarray(g["b15__stack_line_pristine"]).ravel()[0]) == 478
        with pytest.raises(MatlabIndexError) as exc:
            T_Detection(sig, fs, fpt)
        assert exc.value.identifier == "MATLAB:badsubscript"
    else:
        out = T_Detection(sig, fs, fpt)  # must NOT raise
        assert _exact(out[:, 8:12], np.asarray(g["b15__FPT"], dtype=np.float64)[:, 8:12])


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


def test_the_check_t_wave_guard_is_a_no_op() -> None:
    """The fix that looks right, passes review, and changes nothing.

    ``Check_T_Wave.m:143`` has the ``isempty(MP_plus) || isempty(MP_minus)`` guard that
    ``T_Detection`` conspicuously lacks, so borrowing it is the obvious repair for B23 -- and
    it was the plan of record until it was measured.

    On all 178 NaN leads ``MP`` is **0x2**. The guard's own fallback is ``median(MP(:,1))`` on
    an empty column, which is NaN *again*. It is a fourth unreachable block, next to B14, B24
    and B2. MATLAB says so, in ``stage7/semantics__b23_guard_is_a_noop``.

    The real door is `:217`, in T_Detection itself: it tests ``length(Ind_QRS_normal) < 2``
    **before** the `:220` trim that empties it. 178/178 of the NaN leads go through the trim;
    0/178 through the guard. That is what `fixed` repairs.
    """
    g = np.load(STAGE7 / "semantics__b23_guard_is_a_noop.npz")
    assert bool(np.asarray(g["is_empty"]).ravel()[0]), "MP_plus should be empty"
    assert np.isnan(np.asarray(g["fallback"]).ravel()[0]), (
        "median(MP(:,1)) on an empty MP is no longer NaN -- the borrow might work after all"
    )
    assert np.isnan(np.asarray(g["T_type_via_guard"]).ravel()[0]), (
        "Check_T_Wave's guard rescues T_type -- if this fails, reopen the B23 fix decision"
    )


@pytest.mark.slow
@pytest.mark.skipif(not DEEP_RECORDS, reason="run `make goldens-deep`")
def test_each_fixed_arm_moves_at_least_one_lead() -> None:
    """`fixed` mode has no goldens and never can -- so pin what each arm actually *does*.

    The counts are the point. A `fixed` arm that changes nothing is not a fix, it is a
    comment (:func:`test_the_check_t_wave_guard_is_a_no_op` is the cautionary tale). B13's
    arm legitimately moves **0** corpus leads -- it is reachable only from a hand-built FPT --
    and that is recorded here rather than hidden.
    """
    moved = dict.fromkeys(("B9", "B11", "B13", "B15", "B23"), 0)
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
                "B13": ("_b13_clear_zerocrossings", lambda: True),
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
    # And the one that legitimately moves nothing -- recorded, not hidden. B13 is reachable
    # only from a hand-built FPT (see test_b13_stale_tail_corrupts_the_isoline).
    assert moved["B13"] == 0, (
        f"B13's fix now moves {moved['B13']} corpus leads. That is GOOD news -- the corpus can "
        "see it. Promote it out of Group C and update PARITY."
    )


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
# 4. Blindness -- what the cheap gate cannot see (E29).
# ======================================================================================


@pytest.mark.slow
@pytest.mark.skipif(not DEEP_RECORDS, reason="run `make goldens-deep`")
def test_the_final_fpt_is_blind_to_b13_and_b19() -> None:
    """★ The gate that would have shipped a wrong port, and the one that catches it.

    ``FPT`` columns 9-12 are the stage's headline output, exact on all 1849 leads. They are
    also **completely blind** to B13 and B19 -- neither bug executes on any corpus record, so
    a port that simply cleared ``zerocrossings`` every beat and repaired ``isoPosition``
    properly would pass the entire 1849-lead sweep.

    This is E29 restated with different names: *ask what a checkpoint cannot move before
    trusting what it can.* Group C is the answer, and this test is why Group C exists.

    Note it patches ``_b13_clear_zerocrossings`` **alone**, not ``fidelity("fixed")``. Flipping
    the global flag also flips B11, whose ``- 1`` moves ``isoPosition`` on every lead -- so a
    "blindness" measured through the global flag would report B13 as *visible* when what moved
    was a different bug entirely. That mistake was made here first, and the sabotage matrix is
    what surfaced it.
    """
    moved = 0
    n = 0
    for rec in DEEP_RECORDS[:60]:
        for lead in _leads(rec):
            g = _load_ckpts(lead)
            if g is None:
                continue
            n += 1
            sig, fs, fpt = _inputs(g)
            s_f, _s, _i = _prefilter(sig, fs, fpt)
            Dx, _lvl = _wavelet(s_f, fs)
            nxt = float(np.min(np.diff(fpt[:, 5])) * 1.9)
            strict = _isoline(Dx, fpt, fs, nxt, fpt.shape[0])
            with _only(t_detection, "_b13_clear_zerocrossings", lambda: True):
                clean = _isoline(Dx, fpt, fs, nxt, fpt.shape[0])
            if not _exact(strict, clean):
                moved += 1
    assert n > 0
    assert moved == 0, (
        f"clearing zerocrossings per beat moved {moved} of {n} leads. That is GOOD news: "
        "B13 is now visible to the corpus. Promote it out of Group C and update PARITY."
    )


# ======================================================================================
# 5. Tripwires -- the invariants that keep `:326`/`:365` dead.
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

    g = _fix("synth__nbeats5")
    sig, fs, fpt = _sig_fs_fpt(g)
    s_f, _s, _i = _prefilter(sig, fs, fpt)
    Dx, _lvl = w(s_f, fs)
    assert np.isfinite(Dx).all()


# ======================================================================================
# 6. Tier 1 -- the committed regression net, and the end-to-end path.
# ======================================================================================


T1 = sorted(p.stem for p in STAGE7.glob("t1__*.npz")) if STAGE7.exists() else []


@pytest.mark.skipif(not T1, reason="run `make goldens`")
@pytest.mark.parametrize("name", T1)
def test_tier1_real_leads(name: str) -> None:
    """Real leads at 250 / 257 / 360 Hz, committed, running in CI on every push."""
    g = _fix(name)
    sig, fs, fpt = _sig_fs_fpt(g)
    out = T_Detection(sig, fs, fpt)
    want = np.asarray(g["run__FPT"], dtype=np.float64)
    assert _exact(out[:, 8:12], want[:, 8:12]), f"{name} @ {fs} Hz"


@pytest.mark.skipif(not T1, reason="run `make goldens`")
def test_t_detection_writes_only_columns_9_to_12(golden: Any) -> None:
    """The invariant the whole Tier-2 gate rests on.

    ``_inputs`` reconstructs MATLAB's input FPT from the ``@exit`` checkpoint by zeroing
    columns 9-12. That is only exact if ``T_Detection`` touches nothing else and never changes
    the row count. If this fails, the 1849-lead sweep is measuring the wrong thing.
    """
    del golden
    g = _fix(T1[0])
    sig, fs, fpt = _sig_fs_fpt(g)
    out = T_Detection(sig, fs, fpt)
    assert out.shape == fpt.shape
    untouched = [0, 1, 2, 3, 4, 5, 6, 7, 12]
    np.testing.assert_array_equal(out[:, untouched], fpt[:, untouched])


QRST = sorted(p.stem for p in STAGE7.glob("qrst__*.npz")) if STAGE7.exists() else []


@pytest.mark.skipif(not QRST, reason="run `make goldens`")
@pytest.mark.parametrize("name", QRST)
def test_annotate_ecg_multi_qrst_end_to_end(name: str) -> None:
    """``Annotate_ECG_Multi(..., 'QRST')`` -- **both** outputs, on four records.

    Four, not one, and the reason is E24: Stage 5's gate named the single 12-lead record that
    *cannot* see B35, because on a clean 12-lead every lead sees every beat and the fabricated
    cross-channel median row never fires. The 2-lead records at 250 and 360 Hz are where the
    leads genuinely disagree -- and on this path ``Sync_Beats`` runs **twice**, before and
    after ``T_Detection``, so a fabricated row is fed to the T detector on one lead and not
    another. That interaction exists nowhere else and is gated nowhere else.
    """
    g = _fix(name)
    sig = np.asarray(g["signal"], dtype=np.float64)
    fs = float(np.asarray(g["fs"]).ravel()[0])
    assert not bool(np.asarray(g["threw"]).ravel()[0]), "MATLAB threw; the fixture is stale"

    mc, cell = Annotate_ECG_Multi(sig, fs, "QRST")

    want_mc = np.asarray(g["FPT_MultiChannel"], dtype=np.float64)
    assert _exact(mc, want_mc), f"{name}: FPT_MultiChannel diverged"

    nleads = int(np.asarray(g["nleads"]).ravel()[0])
    assert len(cell) == nleads
    for k in range(nleads):
        want = np.asarray(g[f"FPT_Cell_{k + 1:02d}"], dtype=np.float64)
        assert _exact(cell[k], want), f"{name}: FPT_Cell[{k + 1}] diverged"
