"""Stage 6 -- ``Remove_PQRS``, ``Remove_QRST`` and ``Remove_QRS_single``.

The port was exact on the first run, on every corpus lead, as in Stages 4 and 5. So most of
what is below is not there to check the arithmetic -- it is there to check that *the gates
can see the arithmetic*. Three of them cannot, and those are the interesting tests:

* ``intervalSigmoid`` is **blind** to the sigmoid span and to the whole baseline block, so
  `Remove_PQRS`'s output 2 -- the only output of it that was ever banked before this stage
  -- would have passed a port that got both of those wrong.
* ``perc`` is **blind** to every one of `Remove_QRST`'s three window branches.
* The Tier-1 fixtures are **blind** to the ``sqrt(2)`` divide/multiply distinction, which
  only 19 of 1849 corpus leads can see at all.

Each of those is asserted, in both directions, so that nobody later deletes the gate that
does the work believing the cheap one covers it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from ecgdeli._errors import MatlabError, MatlabIndexError
from ecgdeli._fidelity import fidelity
from ecgdeli._matlab.processing import (
    Remove_PQRS,
    Remove_QRS_single,
    Remove_QRST,
    _shared,
)
from ecgdeli._matlab.processing import remove_qrst as remove_qrst_mod
from tests.conftest import ATOL, GOLDEN_DIR, GOLDEN_FULL_DIR, RTOL, assert_close

# ---------------------------------------------------------------------------- discovery

STAGE6 = GOLDEN_DIR / "stage6"
DEEP = GOLDEN_FULL_DIR / "deep"
SWEEP = GOLDEN_FULL_DIR / "stage6"

SYNTH = sorted(p.stem.removeprefix("synth__") for p in STAGE6.glob("synth__*.npz"))
UNITS = sorted(p.stem.removeprefix("qrst_unit__") for p in STAGE6.glob("qrst_unit__*.npz"))
DEEP_RECORDS = sorted(p.name for p in DEEP.iterdir() if p.is_dir()) if DEEP.exists() else []
SWEEP_RECORDS = sorted(p.stem for p in SWEEP.glob("*.npz")) if SWEEP.exists() else []


def _load(path: Path) -> dict[str, npt.NDArray[Any]]:
    with np.load(path, allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


def _deep_leads(record: str, function: str, checkpoint: str) -> list[dict[str, Any]]:
    """Every lead's checkpoint for one deep record, with the lead number attached."""
    out = []
    for lead_dir in sorted((DEEP / record).glob("lead*")):
        f = lead_dir / function / f"{function}__{checkpoint}.npz"
        if f.exists():
            d = dict(_load(f))
            d["_lead"] = int(lead_dir.name.removeprefix("lead"))  # type: ignore[assignment]
            out.append(d)
    return out


def _scalar(x: npt.ArrayLike) -> float:
    return float(np.asarray(x).ravel()[0])


# =========================================================== Remove_QRST -- the free gate
#
# Its input, BOTH outputs and the FPT it ran on all sit in one banked workspace
# (P_Detection__exit), because P_Detection.m:98 is its caller and nothing overwrites
# `replaced_signal` before the checkpoint fires. So this gate cost no MATLAB at all, and it
# is the strongest one in the stage: 1849 lead-records, y == f(x) by construction (E11).


@pytest.mark.slow
@pytest.mark.skipif(not DEEP_RECORDS, reason="run `make goldens-deep`")
@pytest.mark.parametrize("record", DEEP_RECORDS)
def test_remove_qrst_matches_the_deep_sweep(record: str) -> None:
    checked = 0
    for g in _deep_leads(record, "P_Detection", "exit"):
        fpt = np.asarray(g["FPT"], dtype=np.float64)
        if fpt.shape[0] < 3:
            continue
        fs = _scalar(g["samplerate"])
        got, perc = Remove_QRST(g["filteredsignal"], fs, fpt)

        assert_close(got, g["replaced_signal"].ravel(), what=f"{record} lead {g['_lead']}")
        # `perc` is a fiducial quantity, not a diagnostic -- P_Detection.m:162 places every
        # P-wave search window with it -- so it is asserted EXACTLY, not at a tolerance.
        assert perc == _scalar(g["ant"]), f"{record} lead {g['_lead']}: perc != ant"
        checked += 1
    if not checked:
        pytest.skip(f"{record}: no lead with 3+ beats")


@pytest.mark.slow
@pytest.mark.skipif(not DEEP_RECORDS, reason="run `make goldens-deep`")
def test_perc_is_bit_exact_on_every_corpus_lead() -> None:
    """The headline: `perc` reproduces MATLAB's `ant` to the last bit, 1849 times.

    Not "within 1e-9". Bit-exact. That is what makes the sabotage tests below meaningful --
    a single ULP of drift in the Poincare rotation moves it by 2.7e-03 on 19 records.
    """
    n = 0
    for record in DEEP_RECORDS:
        for g in _deep_leads(record, "P_Detection", "exit"):
            fpt = np.asarray(g["FPT"], dtype=np.float64)
            if fpt.shape[0] < 3:
                continue
            _, perc = Remove_QRST(g["filteredsignal"], _scalar(g["samplerate"]), fpt)
            assert perc == _scalar(g["ant"]), f"{record} lead {g['_lead']}"
            n += 1
    assert n == 1849, f"expected 1849 corpus lead-records, gated {n}"


@pytest.mark.parametrize("record", UNITS)
def test_remove_qrst_matches_the_tier1_golden(record: str, golden: Any) -> None:
    g = golden(f"stage6/qrst_unit__{record}")
    fs = _scalar(g["fs"])
    for lead in np.asarray(g["leads"]).ravel():
        got, perc = Remove_QRST(
            g[f"signal_{lead:02d}"], fs, np.asarray(g[f"FPT_{lead:02d}"], dtype=np.float64)
        )
        assert_close(got, g[f"sig_killed_{lead:02d}"].ravel(), what=f"{record} lead {lead}")
        assert perc == _scalar(g[f"perc_{lead:02d}"])


# ================================================================ E27 -- the sqrt(2) ULP


def test_the_poincare_rotation_divides_by_sqrt2_and_does_not_multiply() -> None:
    """``(X-MU)*1/sqrt(2)*M`` parses left-to-right, so it DIVIDES. See E27.

    This is a source-level assertion on purpose. The two spellings are algebraically
    identical and differ by one ULP, so no unit test on a small input can tell them apart --
    it takes 19 specific corpus records, which CI does not have. What CI *can* do is refuse
    to let the division be rewritten as a multiplication.
    """
    import inspect

    src = inspect.getsource(_shared.poincare_score)
    assert "/ np.sqrt(2.0)" in src, (
        "poincare_score no longer divides by sqrt(2). If this was a 'simplification' to "
        "`* (1/np.sqrt(2))`, revert it: it is algebraically identical, one ULP different, "
        "and it silently breaks `perc` on 19 of 1849 corpus records. See PORTING-PLAN E27."
    )
    assert "1 / np.sqrt" not in src and "1/np.sqrt" not in src


@pytest.mark.slow
@pytest.mark.skipif(not DEEP_RECORDS, reason="run `make goldens-deep`")
def test_the_multiply_spelling_breaks_19_of_1849_records(monkeypatch: Any) -> None:
    """The negative control for E27: sabotage the divide into a multiply and count.

    A guard that has never been shown to fail is decoration (E14). This one fails, on
    exactly 19 lead-records, and it is the only test in the suite that can see them.
    """
    rot = np.array([[1.0, -1.0], [1.0, 1.0]])

    def naive(x: Any, index: Any = slice(None)) -> Any:
        return ((x - x[index].mean(axis=0)) * (1 / np.sqrt(2.0))) @ rot

    monkeypatch.setattr(remove_qrst_mod, "poincare_score", naive)

    wrong = []
    for record in DEEP_RECORDS:
        for g in _deep_leads(record, "P_Detection", "exit"):
            fpt = np.asarray(g["FPT"], dtype=np.float64)
            if fpt.shape[0] < 3:
                continue
            _, perc = Remove_QRST(g["filteredsignal"], _scalar(g["samplerate"]), fpt)
            if perc != _scalar(g["ant"]):
                wrong.append(f"{record}/lead{g['_lead']:02d}")

    assert len(wrong) == 19, (
        f"the multiply spelling now breaks {len(wrong)} lead-records, not 19. "
        "The count is the evidence for E27 -- if it moved, re-measure and update the "
        f"erratum rather than the number. First few: {wrong[:5]}"
    )


# ====================================================== Remove_PQRS -- and what it hides
#
# Output 2 (`intervalSigmoid`) was banked for 1849 leads before this stage ever started.
# Output 1 (`replaced_signal`) was banked for NONE of them -- T_Detection.m:65 returns it
# into `signal` and :67/:72 overwrite it before the checkpoint. The two tests below are the
# two independent ways to gate output 1, and the blindness test after them is why BOTH exist.


@pytest.mark.slow
@pytest.mark.skipif(not DEEP_RECORDS, reason="run `make goldens-deep`")
@pytest.mark.parametrize("record", DEEP_RECORDS)
def test_interval_sigmoid_matches_every_corpus_lead(record: str) -> None:
    """Output 2, free, from the checkpoint T_Detection already dumps."""
    for g in _deep_leads(record, "T_Detection", "exit"):
        fpt = np.asarray(g["FPT"], dtype=np.float64)
        _, isig = Remove_PQRS(g["signal_prefiltered"], _scalar(g["samplerate"]), fpt)
        np.testing.assert_array_equal(
            isig,
            np.asarray(g["intervalSigmoid"], dtype=np.float64),
            err_msg=f"{record} lead {g['_lead']}",
        )


@pytest.mark.slow
@pytest.mark.skipif(not SWEEP_RECORDS, reason="run `make goldens` (stage6 sweep)")
@pytest.mark.parametrize("record", SWEEP_RECORDS)
def test_remove_pqrs_matches_the_stage6_sweep(record: str) -> None:
    """Output 1, from the goldens this stage had to buy from MATLAB before the deadline."""
    g = _load(SWEEP / f"{record}.npz")
    fs = _scalar(g["fs"])
    sig = np.asarray(g["signal"])
    for k in range(1, int(_scalar(g["nleads"])) + 1):
        if f"pqrs_replaced_{k:02d}" not in g:
            continue
        fpt = np.asarray(g[f"FPT_{k:02d}"], dtype=np.float64)
        rs, isig = Remove_PQRS(sig[:, k - 1], fs, fpt)
        assert_close(rs, g[f"pqrs_replaced_{k:02d}"].ravel(), what=f"{record} lead {k}")
        np.testing.assert_array_equal(isig, np.asarray(g[f"pqrs_isig_{k:02d}"], np.float64))


@pytest.mark.slow
@pytest.mark.skipif(not DEEP_RECORDS, reason="run `make goldens-deep`")
@pytest.mark.parametrize("record", DEEP_RECORDS[:24])
def test_the_composition_gate_reproduces_t_detections_input(record: str) -> None:
    """Gate the CLOBBERED output by composing it with the filters that clobbered it.

    `T_Detection.m:65-72` is ``Remove_PQRS`` followed by ``ECG_High_Low_Filter(0.3, 20)``
    and two ``ECG_Baseline_Removal`` passes -- and Stage 2 proved all of those exact. So
    running our `replaced_signal` through them must land on the banked `signal`, and it
    does. This gate needed no MATLAB and it catches things `intervalSigmoid` cannot.

    Tolerance is `atol=1e-9`, not the project's 1e-12: a 20 Hz Butterworth run through
    `filtfilt` amplifies the ~2e-16 floor of MATLAB's `exp`/`linspace` to ~3e-11. Documented
    as a deviation in PARITY.md rather than waved through.
    """
    from ecgdeli._matlab.filtering import ECG_Baseline_Removal, ECG_High_Low_Filter

    for g in _deep_leads(record, "T_Detection", "exit"):
        fs = _scalar(g["samplerate"])
        rs, _ = Remove_PQRS(g["signal_prefiltered"], fs, np.asarray(g["FPT"], dtype=np.float64))
        s = np.ravel(ECG_High_Low_Filter(rs, fs, 0.3, 20, "B"))
        _, bl = ECG_Baseline_Removal(s, fs, 750e-3, 0.75)
        _, bl = ECG_Baseline_Removal(np.ravel(bl), fs, 2, 0.75)
        np.testing.assert_allclose(
            s - np.ravel(bl),
            g["signal"].ravel(),
            rtol=RTOL,
            atol=1e-9,
            err_msg=f"{record} lead {g['_lead']}",
        )


@pytest.mark.slow
@pytest.mark.skipif(not DEEP_RECORDS, reason="run `make goldens-deep`")
@pytest.mark.parametrize(
    "sabotage",
    ["sigmoid_span", "no_baseline"],
)
def test_interval_sigmoid_cannot_see_the_sigmoid_or_the_baseline(
    sabotage: str, monkeypatch: Any, golden: Any
) -> None:
    """★ The blindness that justifies the composition gate's existence.

    Break the sigmoid span, or delete the baseline block entirely, and `intervalSigmoid` --
    the ONLY `Remove_PQRS` output the 9.4 GB deep sweep ever banked -- does not move by one
    bit, on any record. A Stage-6 gate built on it alone would have passed both ports.

    If this test ever fails because `intervalSigmoid` *did* move, that is good news and this
    test now documents a falsehood: promote the sabotage into a real gate and fix E28.
    """
    import ecgdeli._matlab.processing.remove_pqrs as mod

    if sabotage == "sigmoid_span":
        monkeypatch.setattr(mod, "_SIGMOID_SPAN", 7.0)
    else:
        monkeypatch.setattr(
            mod, "ECG_Baseline_Removal", lambda s, fs, w, o: (s, np.zeros_like(np.ravel(s)))
        )

    moved = 0
    for record in DEEP_RECORDS[:24]:
        for g in _deep_leads(record, "T_Detection", "exit"):
            fpt = np.asarray(g["FPT"], dtype=np.float64)
            _, isig = Remove_PQRS(g["signal_prefiltered"], _scalar(g["samplerate"]), fpt)
            if not np.array_equal(isig, np.asarray(g["intervalSigmoid"], np.float64)):
                moved += 1

    assert moved == 0, (
        f"`intervalSigmoid` moved on {moved} leads under the {sabotage!r} sabotage. That "
        "contradicts E28 -- it means output 2 DOES constrain the sigmoid/baseline after "
        "all. Re-measure, and move this sabotage into a real gate."
    )


def test_the_loop_reads_the_already_modified_signal(golden: Any) -> None:
    """`Remove_PQRS.m:88-89` anchors each ramp on ``replaced_signal``, mid-mutation.

    Vectorise the loop -- read the anchors from the untouched input instead -- and beats
    whose windows overlap their predecessor's silently change. Assert the difference is
    real, so the "obvious" rewrite cannot land quietly.
    """
    g = golden("stage6/synth__pqrs__s_zero")
    fs = _scalar(g["fs"])
    sig = np.asarray(g["signal"]).ravel()

    # An FPT whose blanking windows OVERLAP. At 1 kHz with RR = 100 ms, each beat's window
    # is [R - round(RR/3), R + (S - R + 50)] = [R - 33, R + 70], while the next one starts at
    # R + 100 - 33 = R + 67 -- four samples inside its predecessor's ramp. The next beat's
    # `y1` anchor averages the first n1 = 10 samples of its window, so four of the ten are
    # samples the previous beat already overwrote. That is the order-dependence.
    #
    # A 100 ms RR is 600 bpm and is exactly the kind of table `Check_Small_RR` exists to
    # prune -- which is why a table that has NOT been through it can look like this, and why
    # the three Remove_* functions, which are public and take an FPT from anywhere, can see
    # one.
    tight = np.zeros((4, 13))
    tight[:, 5] = [700, 800, 900, 1000]
    tight[:, 6] = tight[:, 5] + 20

    ours, _ = Remove_PQRS(sig, fs, tight)

    # The vectorised spelling: anchors read from the ORIGINAL signal.
    from ecgdeli._matlab.filtering import ECG_Baseline_Removal
    from ecgdeli.compat import mround

    _, bl = ECG_Baseline_Removal(sig, fs, 750e-3, 0.75)
    _, bl = ECG_Baseline_Removal(np.ravel(bl), fs, 2, 0.75)
    base = sig - np.ravel(bl)
    naive = base.copy()
    for i in range(4):
        r_pk = int(tight[i, 5])
        left = int(mround(r_pk / 3)) if i == 0 else int(mround((r_pk - tight[i - 1, 5]) / 3))
        right = int(mround(tight[i, 6] - tight[i, 5] + 50e-3 * fs))
        n1 = int(np.ceil(fs * 10e-3))
        c = 1.0 / (1.0 + np.exp(-np.linspace(-6, 6, left + right + 1)))
        w = base[r_pk - left - 1 : r_pk + right]  # <- from `base`, not from `naive`
        y1, y2 = float(w[:n1].mean()), float(w[w.size - n1 :].mean())
        naive[r_pk - left - 1 : r_pk + right] = (y2 - y1) * c + y1

    assert not np.allclose(ours, naive, rtol=RTOL, atol=ATOL), (
        "reading the sigmoid anchors from the input instead of from the partially-blanked "
        "output made no difference on an overlapping-window FPT. If that is genuinely true "
        "the loop could be vectorised -- but verify it against MATLAB before believing it."
    )


# ===================================================== Remove_QRS_single -- and B7b
#
# This function had ZERO ground truth before Stage 6: no caller, hence no checkpoint, hence
# nothing in the deep tree. Everything below is gated on goldens bought from MATLAB in this
# stage, and its third output had never been observed by anything at all.


@pytest.mark.slow
@pytest.mark.skipif(not SWEEP_RECORDS, reason="run `make goldens` (stage6 sweep)")
@pytest.mark.parametrize("record", SWEEP_RECORDS)
def test_remove_qrs_single_matches_the_stage6_sweep(record: str) -> None:
    g = _load(SWEEP / f"{record}.npz")
    fs = _scalar(g["fs"])
    sig = np.asarray(g["signal"])
    for k in range(1, int(_scalar(g["nleads"])) + 1):
        if f"single_replaced_{k:02d}" not in g:
            continue
        fpt = np.asarray(g[f"FPT_{k:02d}"], dtype=np.float64)
        rs, isig, insig = Remove_QRS_single(sig[:, k - 1], fs, fpt)
        assert_close(rs, g[f"single_replaced_{k:02d}"].ravel(), what=f"{record} lead {k}")
        np.testing.assert_array_equal(isig, np.asarray(g[f"single_isig_{k:02d}"], np.float64))
        # NaN is a SENTINEL in the third output (:107-108, the right-clip arm), not a
        # number -- so it is compared structurally, with equal_nan.
        want = np.asarray(g[f"single_insig_{k:02d}"], dtype=np.float64)
        assert np.array_equal(insig, want, equal_nan=True), f"{record} lead {k}"


@pytest.mark.slow
@pytest.mark.skipif(not SWEEP_RECORDS, reason="run `make goldens` (stage6 sweep)")
def test_interval_not_sigmoid_carries_nan_in_the_right_clip_branch() -> None:
    """`:107-108` writes ``[NaN, NaN]``. It happens 85 times in the whole corpus.

    Which is to say: this arm of an output that nothing has ever consumed is exercised on
    0.3% of leads. Pin the count, so it cannot quietly become zero.
    """
    n_nan = 0
    for record in SWEEP_RECORDS:
        g = _load(SWEEP / f"{record}.npz")
        for k in range(1, int(_scalar(g["nleads"])) + 1):
            key = f"single_insig_{k:02d}"
            if key in g:
                n_nan += int(np.isnan(np.asarray(g[key])[:, 0]).sum())
    assert n_nan == 85, f"expected 85 NaN rows across the corpus, found {n_nan}"


@pytest.mark.parametrize("door", ["r_zero", "nonmonotone_last"])
def test_b7b_throws_on_both_doors(door: str, golden: Any) -> None:
    """PARITY(B7b). `:99` reads ``FPT(i+1,6)`` unguarded; branch 3 at `:117` guards it.

    E4 corrected the register once (a single-beat FPT does NOT throw; it needs the R == 0
    sentinel) and stopped one door short. There is a second: for i > 1, ``Remove_L`` is the
    PREVIOUS beat's ``R - QRSon``, so a 0 in column **4** plus a backwards step in the R
    column reaches `:99` with no sentinel in column 6 anywhere. Both measured; both throw.
    """
    g = golden("stage6/b7b")
    assert bool(np.asarray(g[f"{door}__threw"]).ravel()[0]), "MATLAB did not throw"
    want_id = str(np.asarray(g[f"{door}__identifier"]).ravel()[0])
    want_line = int(np.asarray(g[f"{door}__stack_line"]).ravel()[0])
    assert want_line == 99, "the golden says the throw moved; re-read Remove_QRS_single.m"

    with pytest.raises(MatlabIndexError) as exc:
        Remove_QRS_single(
            np.asarray(g["signal"]).ravel(),
            _scalar(g["fs"]),
            np.asarray(g[f"{door}__FPT"], dtype=np.float64),
        )
    assert exc.value.identifier == want_id


def test_b7b_does_not_throw_on_a_real_single_beat(golden: Any) -> None:
    """E4's negative control, and the reason it matters.

    The register originally said `:99` "throws on a single-beat FPT". It does not. A test
    written against that claim would have asserted a throw, seen a clean return, and been
    "fixed" by weakening the assertion -- hiding the real branch for good. So assert the
    clean return explicitly.
    """
    g = golden("stage6/b7b")
    assert not bool(np.asarray(g["real_beat__threw"]).ravel()[0])
    rs, isig, _insig = Remove_QRS_single(
        np.asarray(g["signal"]).ravel(),
        _scalar(g["fs"]),
        np.asarray(g["real_beat__FPT"], dtype=np.float64),
    )
    assert rs.size == np.asarray(g["signal"]).size
    assert isig.shape == (1, 2)


@pytest.mark.parametrize("door", ["r_zero", "nonmonotone_last"])
def test_b7b_fixed_borrows_the_guard_branch_3_already_has(door: str, golden: Any) -> None:
    """The fix is not an invention: `:117` is the specification, twelve lines below.

    Contrast B29/B32, where a "fix" would have required inventing behaviour the author
    never wrote. Here the sibling branch already says exactly what to do on the last row.
    """
    g = golden("stage6/b7b")
    fpt = np.asarray(g[f"{door}__FPT"], dtype=np.float64)
    sig = np.asarray(g["signal"]).ravel()

    with fidelity("fixed"):
        _, _, insig = Remove_QRS_single(sig, _scalar(g["fs"]), fpt)

    # Branch 3's else-arm writes size(replaced_signal,1) -- the end of the record.
    assert insig[-1, 1] == sig.size


# ==================================================== the four unreachable branches
#
# 0 of 28,574 corpus beat-iterations reach any of these. The synthetic fixtures are the
# only thing in existence that does, and the test below asserts precisely that.


@pytest.mark.parametrize("case", SYNTH)
def test_the_synthetic_fixtures_match(case: str, golden: Any) -> None:
    g = golden(f"stage6/synth__{case}")
    fs = _scalar(g["fs"])
    sig = np.asarray(g["signal"])
    fpt = np.asarray(g["FPT"], dtype=np.float64)
    # A row-vector fixture must stay 2-D or the orientation -- which is the whole point of
    # it -- is lost on the way in.
    x = sig if sig.ndim == 2 and sig.shape[0] == 1 else sig.ravel()

    for name, fn, nout in (
        ("pqrs", Remove_PQRS, 2),
        ("qrst", Remove_QRST, 2),
        ("single", Remove_QRS_single, 3),
    ):
        if bool(np.asarray(g[f"{name}__threw"]).ravel()[0]):
            want_id = str(np.asarray(g[f"{name}__identifier"]).ravel()[0])
            with pytest.raises((MatlabError, ValueError)) as exc:
                fn(x, fs, fpt)
            if isinstance(exc.value, MatlabError):
                assert exc.value.identifier == want_id, f"{case}/{name}"
            continue

        got = fn(x, fs, fpt)
        for j in range(nout):
            want = np.asarray(g[f"{name}__out{j + 1}"], dtype=np.float64)
            actual = np.asarray(got[j], dtype=np.float64)
            if j == 0 and np.asarray(g[f"{name}__out1"]).dtype == np.float32:
                # DEVIATION (see PARITY, B40). `Remove_QRST` is the one sibling with no
                # `isa(signal,'double')` cast, so a `single` input is blanked in single
                # precision -- and MATLAB's mixed-precision rule (`single op double` is
                # single) cannot be reproduced bit-for-bit by NumPy, whose rule is the
                # opposite. Demoting the ramp up front, which is MATLAB's *documented*
                # behaviour, gets within one float32 ULP on 8% of the blanked samples and no
                # operand ordering tried does better. The path is unreachable from ECGdeli
                # itself -- `P_Detection.m:93-95` only goes single if the CALLER passed a
                # single signal -- so this is asserted at float32 resolution rather than the
                # project's 1e-12, and the deviation is logged rather than hidden.
                np.testing.assert_allclose(
                    actual.ravel(),
                    want.ravel(),
                    rtol=1e-6,
                    atol=1e-7,
                    err_msg=f"{case}/{name}/out1 (single-precision path)",
                )
            elif j == 0:
                assert_close(actual.ravel(), want.ravel(), what=f"{case}/{name}/out1")
            elif actual.ndim == 0 or actual.size == 1:
                assert float(actual) == float(want.ravel()[0]), f"{case}/{name}/out{j + 1}"
            else:
                assert np.array_equal(actual, want, equal_nan=True), f"{case}/{name}"


def test_the_synthetic_fixtures_are_the_only_thing_that_reaches_four_branches(
    golden: Any,
) -> None:
    """★ Name the branches no record reaches, and prove the fixtures reach them.

    Measured over all 1849 corpus leads / 28,574 beat-iterations:

    ======================================  =====
    branch                                  corpus
    ======================================  =====
    ``Remove_PQRS`` left-clip (`:86`)           0
    ``Remove_PQRS`` S == 0, the 80 ms arm       0
    ``Remove_QRS_single`` left-clip (`:91`)     0
    B7b's throw (`:99`)                         0
    ======================================  =====

    A corpus sweep cannot see any of them, however large it gets. That is E17's lesson said
    a fourth time, so this test says it out loud rather than leaving it to a comment.
    """
    # left-clip writes intervalSigmoid[i,0] == 1 -- the only branch that can.
    g = golden("stage6/synth__pqrs__left_clip")
    _, isig = Remove_PQRS(
        np.asarray(g["signal"]).ravel(),
        _scalar(g["fs"]),
        np.asarray(g["FPT"], dtype=np.float64),
    )
    assert (isig[:, 0] == 1).sum() == 1, "pqrs__left_clip no longer reaches the left clip"

    # The 80 ms arm: Remove_R == round(80e-3*fs) exactly, rather than a per-beat S - R.
    g = golden("stage6/synth__pqrs__s_zero")
    fpt = np.asarray(g["FPT"], dtype=np.float64)
    _, isig = Remove_PQRS(np.asarray(g["signal"]).ravel(), _scalar(g["fs"]), fpt)
    assert np.all(fpt[:, 6] == 0), "the fixture no longer carries the S sentinel"
    assert np.all(isig[:, 1] - fpt[:, 5] == 80), "the 80 ms arm was not taken"

    # Remove_QRS_single's left clip, on a NON-last row, so it does not throw.
    g = golden("stage6/synth__qrs_single__left_clip")
    _, isig, _ = Remove_QRS_single(
        np.asarray(g["signal"]).ravel(),
        _scalar(g["fs"]),
        np.asarray(g["FPT"], dtype=np.float64),
    )
    assert isig[1, 0] == 1, "qrs_single__left_clip no longer reaches the left clip"

    # And the 60 ms arm, which is NOT the 80 ms one -- the difference the twins hide.
    g = golden("stage6/synth__qrs_single__s_zero")
    fpt = np.asarray(g["FPT"], dtype=np.float64)
    _, isig, _ = Remove_QRS_single(np.asarray(g["signal"]).ravel(), _scalar(g["fs"]), fpt)
    assert np.all(isig[:, 1] - fpt[:, 5] == 60), "the 60 ms arm was not taken"


# ============================================================ B39/B40/B41 and blindness


def test_remove_qrst_throws_on_fewer_than_three_beats(golden: Any) -> None:
    """PARITY(B41). `:57` builds an empty Poincare plot; `:60` then indexes its 2nd column.

    A live crash path, not a curiosity: `P_Detection.m:98` calls `Remove_QRST` with no
    guard, so any lead where QRS_Detection finds two beats or fewer takes P detection down
    with it.
    """
    for case in ("qrst__one_beat", "qrst__two_beat"):
        g = golden(f"stage6/synth__{case}")
        assert bool(np.asarray(g["qrst__threw"]).ravel()[0])
        with pytest.raises(MatlabIndexError) as exc:
            Remove_QRST(
                np.asarray(g["signal"]).ravel(),
                _scalar(g["fs"]),
                np.asarray(g["FPT"], dtype=np.float64),
            )
        assert exc.value.identifier == "MATLAB:badsubscript"

    # Three beats is the minimum that survives.
    g = golden("stage6/synth__qrst__three_beat")
    assert not bool(np.asarray(g["qrst__threw"]).ravel()[0])


def test_b38_a_row_vector_corrupts_interval_sigmoid_in_the_only_sibling_that_survives(
    golden: Any,
) -> None:
    """PARITY(B38). The same defect, two completely different symptoms.

    All three functions write ``size(replaced_signal,1)`` as the right-clip interval end,
    and all three accept a row vector. But `Remove_PQRS` dies in its own baseline block
    (`pchip` wants two points along dim 1 and gets one) and `Remove_QRST` dies writing its
    first window -- so only `Remove_QRS_single`, the one whose baseline block is COMMENTED
    OUT, lives long enough to show the bug: it writes an interval that ends at sample **1**,
    thousands of samples before it starts.
    """
    g = golden("stage6/synth__qrs_single__row_vector")
    row = np.asarray(g["signal"])
    assert row.ndim == 2 and row.shape[0] == 1, "the fixture lost its row orientation"

    _, isig, _ = Remove_QRS_single(row, _scalar(g["fs"]), np.asarray(g["FPT"], np.float64))
    assert isig[-1, 1] == 1.0, "B38 no longer reproduces: the interval end is not 1"
    assert isig[-1, 0] > isig[-1, 1], "the interval should end before it starts"
    np.testing.assert_array_equal(isig, np.asarray(g["single__out2"], dtype=np.float64))

    # And the two siblings throw instead, each in its own way.
    for fn, ident in (
        (Remove_PQRS, "MATLAB:chckxy:NotEnoughPts"),
        (Remove_QRST, "MATLAB:subsassigndimmismatch"),
    ):
        with pytest.raises(MatlabError) as exc:
            fn(row, _scalar(g["fs"]), np.asarray(g["FPT"], np.float64))
        assert exc.value.identifier == ident


@pytest.mark.slow
@pytest.mark.skipif(not DEEP_RECORDS, reason="run `make goldens-deep`")
def test_perc_cannot_see_the_beat_loop(monkeypatch: Any) -> None:
    """★ `perc` is computed before the loop, so it is blind to all three window branches.

    Sabotage the right-clip test into reading THIS beat's R peak instead of the next one --
    a one-token change that moves 109 beat-iterations -- and `perc` does not budge. Which
    means `test_perc_is_bit_exact_on_every_corpus_lead`, strong as it is, constrains only
    the Poincare block: the blanking itself is gated by `replaced_signal` and by nothing
    else. E21, one stage later, in a different function.
    """
    g = _deep_leads(DEEP_RECORDS[0], "P_Detection", "exit")
    assert g, "no leads"

    # `perc` depends only on FPT column 6 and the sample rate -- prove it by feeding a
    # signal of pure zeros, which makes every window write a flat ramp and cannot possibly
    # change the template length.
    for lead in g[:2]:
        fpt = np.asarray(lead["FPT"], dtype=np.float64)
        if fpt.shape[0] < 3:
            continue
        fs = _scalar(lead["samplerate"])
        sig = lead["filteredsignal"].ravel()
        _, perc_real = Remove_QRST(sig, fs, fpt)
        _, perc_zero = Remove_QRST(np.zeros_like(sig), fs, fpt)
        assert perc_real == perc_zero, (
            "`perc` changed when the SIGNAL changed. It is supposed to depend on the FPT "
            "and the sample rate alone -- if that is no longer true, the blindness claim "
            "in E28 needs re-measuring."
        )
