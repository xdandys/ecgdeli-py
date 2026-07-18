"""Stage 6 -- ``remove_pqrs``, ``remove_qrst`` and ``remove_qrs_single``.

``remove_qrst`` and ``remove_pqrs`` both run inside the pipeline (``p_detection.py:305`` and
``t_detection.py:184``), so their end-to-end arithmetic is gated by ``test_regression.py`` on
eight oracle records. What is left here is the branch behaviour those records do not reach --
measured over the whole 1849-lead corpus, **zero** leads take the left clips, the S == 0 arms,
or B7b's throw -- plus the blindness claims that say which gate does the real work.

Two things make these tests cheap to self-generate:

* ``intervalSigmoid``/``intervalNotSigmoid`` depend only on the FPT, the sample rate and the
  signal's **length** -- never its sample values. So a ``synth_ecg`` beat train substitutes for
  the MATLAB-generated signal with no loss on every geometry assertion.
* ``perc`` likewise depends only on FPT column 6 and the sample rate (that is E28's whole
  point). So the values MATLAB banked are reproducible here **exactly**, from a hand-built FPT
  on a synthetic signal, and are pinned below as constants rather than loaded from an ``.npz``.

``remove_qrs_single`` is the exception and is called out in ``test_remove_qrs_single_arithmetic_
is_recorded_as_uncovered``: it has no caller anywhere in ``src/``, so the oracle cannot reach
it, and the MATLAB sweep that gated its sample values is gone. Its geometry is pinned here; its
arithmetic is not pinned by anything, and that is recorded rather than papered over.
"""

from __future__ import annotations

import importlib
import inspect

import numpy as np
import pytest

from ecgdeli._errors import MatlabError, MatlabIndexError
from ecgdeli._fidelity import fidelity
from ecgdeli.compat import F64
from ecgdeli.core.processing import (
    _shared,
    remove_pqrs,
    remove_qrs_single,
    remove_qrst,
)
from tests._synth import real_ecg, synth_ecg
from tests.conftest import ATOL, RTOL, register

FS = 1000.0

#: A 5400-sample beat train. Long enough for every FPT below to sit inside it with margin, and
#: irrelevant to the results except through its length -- see the module docstring.
SIGNAL: F64 = synth_ecg(n_beats=7, rr=0.8)


def _fpt(**cols: list[float]) -> F64:
    """An FPT with the named 0-based columns set. Column 4 = QRS onset, 5 = Q, 6 = R (the R
    peak MATLAB calls column 6), 7 = S, 8 = QRS offset.
    """
    n = len(next(iter(cols.values())))
    fpt: F64 = np.zeros((n, 13), dtype=np.float64)
    for key, vals in cols.items():
        fpt[:, int(key.lstrip("_"))] = vals
    return fpt


def _qrs(r_peaks: list[float], *, dq: float = 20.0) -> F64:
    """A plain QRS table: onset/Q/R/S/offset evenly spaced ``dq`` samples around each R peak."""
    return _fpt(
        _3=[r - 2 * dq for r in r_peaks],
        _4=[r - dq for r in r_peaks],
        _5=list(r_peaks),
        _6=[r + dq for r in r_peaks],
        _7=[r + 2 * dq for r in r_peaks],
    )


# ================================================================ E27 -- the sqrt(2) ULP


def test_the_poincare_rotation_divides_by_sqrt2_and_does_not_multiply() -> None:
    """``(X-MU)*1/sqrt(2)*M`` parses left-to-right, so it DIVIDES. See E27.

    This is a source-level assertion on purpose. The two spellings are algebraically identical
    and differ by one ULP, so **no unit test on any input can tell them apart** -- the ULP only
    becomes decisive through the inclusive ``>=``/``<=`` at ``remove_qrst.py:122/124``, on data
    with exactly the right marginal geometry. It took 19 specific corpus leads of 1849, and the
    sweep that found them is gone (R3a). What CI can still do is refuse to let the division be
    rewritten as a multiplication.

    The measured count lives in ``register.toml`` (``[gate_c] e27_multiply_spelling``) so the
    evidence for this guard survives as a recorded fact rather than as a deleted test. See
    ``test_the_e27_measurement_is_recorded_rather_than_implied``.
    """
    src = inspect.getsource(_shared.poincare_score)
    assert "/ np.sqrt(2.0)" in src, (
        "poincare_score no longer divides by sqrt(2). If this was a 'simplification' to "
        "`* (1/np.sqrt(2))`, revert it: it is algebraically identical, one ULP different, "
        "and it silently breaks `perc` on 19 of 1849 corpus records. See PORTING-PLAN E27."
    )
    assert "1 / np.sqrt" not in src and "1/np.sqrt" not in src


def test_the_e27_measurement_is_recorded_rather_than_implied() -> None:
    """A guard that has never been shown to fail is decoration (E14).

    The sabotage test that *did* show it failing needed all 1849 corpus leads, and the harness
    that produced them died in R3a. Rather than let the source-grep above stand as an unbacked
    assertion, the measurement it rests on is recorded in the register -- the same move
    ``stale_rms_base`` made. If someone later decides the grep is paranoid, this is the number
    they have to argue with.
    """
    assert register()["gate_c"]["e27_multiply_spelling"] == "19 of 1849"


# ============================================ perc -- exact, and blind to everything else


@pytest.mark.parametrize(
    ("label", "r_peaks", "want"),
    [
        # Each of these `perc` values was banked from MATLAB for exactly this FPT. `perc` reads
        # nothing but column 6 and the sample rate, so they are reproduced here bit-for-bit
        # without the signal MATLAB used -- the values are MATLAB ground truth, not a
        # freeze-from-Python.
        ("even_800ms", [700.0, 1500.0, 2300.0, 3100.0], 0.602996254681648),
        ("three_beat", [1500.0, 2300.0, 3100.0], 0.602996254681648),
        (
            "alternating",
            [600.0, 1400.0, 1700.0, 2500.0, 2800.0, 3600.0, 3900.0, 4700.0],
            0.32051282051282054,
        ),
    ],
)
def test_perc_reproduces_matlabs_banked_value_exactly(
    label: str, r_peaks: list[float], want: float
) -> None:
    """``perc`` is a fiducial quantity, not a diagnostic -- ``p_detection.py:445`` places every
    P-wave search window with it -- so it is asserted with ``==``, not at a tolerance.

    Bit-exact, on a synthetic signal, against numbers MATLAB produced. That is only possible
    because ``perc`` is computed before the blanking loop from the FPT alone (E28), which is
    the same property the blindness test below turns into a warning.
    """
    _, perc = remove_qrst(SIGNAL, FS, _qrs(r_peaks))
    assert perc == want, f"{label}: perc drifted from MATLAB's banked value"


def test_an_irregular_rhythm_drives_perc_through_the_poincare_fallback() -> None:
    """``:118``'s fallback fires when under a third of the beats survive the Poincare filter.

    An alternating 800/300 ms rhythm has enough RR variance that the two-pass filter rejects
    almost everything, ``L2`` is recomputed from the selected beats' median, and ``perc``
    lands at 0.32 instead of the clean rhythm's 0.60. Nearly half the template.
    """
    _, regular = remove_qrst(SIGNAL, FS, _qrs([600.0 + 550.0 * i for i in range(8)]))
    _, irregular = remove_qrst(
        SIGNAL, FS, _qrs([600.0, 1400.0, 1700.0, 2500.0, 2800.0, 3600.0, 3900.0, 4700.0])
    )
    assert irregular != regular
    assert irregular < 0.5 < regular, "the fallback no longer moves perc across half a template"


def test_perc_cannot_see_the_beat_loop() -> None:
    """★ ``perc`` is computed before the loop, so it is blind to all three window branches.

    Feed a signal of pure zeros -- which changes every blanked sample -- and ``perc`` does not
    budge, because it reads only FPT column 6 and the sample rate. Which means the ``perc``
    assertions above, exact as they are, constrain only the Poincare block: **the blanking
    itself is gated by ``sig_killed`` and by nothing else.** E21, one stage later, in a
    different function.

    Asserted in both directions -- that ``perc`` held *and* that the signal genuinely moved --
    because a blindness claim whose sabotage silently did nothing proves nothing.
    """
    fpt = _qrs([600.0 + 550.0 * i for i in range(8)])
    killed_real, perc_real = remove_qrst(SIGNAL, FS, fpt)
    killed_zero, perc_zero = remove_qrst(np.zeros_like(SIGNAL), FS, fpt)

    assert perc_real == perc_zero, (
        "`perc` changed when the SIGNAL changed. It is supposed to depend on the FPT and the "
        "sample rate alone -- if that is no longer true, E28's blindness claim needs "
        "re-measuring."
    )
    assert not np.allclose(killed_real, killed_zero), (
        "the zeroed signal produced the same blanked output, so the sabotage did nothing and "
        "the blindness above is vacuous"
    )


# ==================================== remove_pqrs -- and the output that hides the work


@pytest.mark.parametrize("sabotage", ["sigmoid_span", "no_baseline"])
def test_interval_sigmoid_cannot_see_the_sigmoid_or_the_baseline(
    sabotage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """★ E28. Break the sigmoid span, or delete the baseline block entirely, and
    ``intervalSigmoid`` -- the only ``remove_pqrs`` output the deep sweep ever banked -- does
    not move by one bit.

    A Stage-6 gate built on it alone would have passed both broken ports. ``replaced_signal``,
    the output that *does* constrain them, was banked for **no** corpus lead:
    ``T_Detection.m:65`` returns it into ``signal`` and ``:67``/``:72`` overwrite it before the
    checkpoint fires.

    Both directions are asserted -- that output 2 held, *and* that output 1 genuinely moved.
    The corpus version of this test could only assert the first half; it had to trust that the
    sabotage bit. Here that is checked, which makes this the stronger form of the same claim.

    This is the one test in the file that needs a **real** lead rather than ``synth_ecg``.
    ``synth_ecg``'s baseline is flat, so ``y1 == y2`` across every blanked window and the ramp
    ``(y2 - y1) * c + y1`` collapses to a constant -- making the sigmoid's shape invisible and
    the sabotage vacuous. It takes a genuine baseline offset across the window for the span to
    matter at all.
    """
    lead, fs = real_ecg("ludb__data_1")
    x: F64 = np.ascontiguousarray(lead[:, 0])
    fpt = _qrs([700.0, 1500.0, 2300.0, 3100.0])
    base_rs, base_isig = remove_pqrs(x, fs, fpt)

    # The package re-exports `remove_pqrs` (the function) under the module's name, so reach the
    # module object through import_module rather than the shadowed `processing.remove_pqrs` attr.
    pqrs_mod = importlib.import_module("ecgdeli.core.processing.remove_pqrs")
    if sabotage == "sigmoid_span":
        # remove_qrs_single's span, not this one's
        monkeypatch.setattr(pqrs_mod, "_SIGMOID_SPAN", 7.0)
    else:
        monkeypatch.setattr(
            pqrs_mod, "ecg_baseline_removal", lambda s, fs, w, o: (s, np.zeros_like(np.ravel(s)))
        )
    broke_rs, broke_isig = remove_pqrs(x, fs, fpt)

    np.testing.assert_array_equal(
        broke_isig,
        base_isig,
        err_msg=(
            f"`intervalSigmoid` moved under the {sabotage!r} sabotage. That contradicts E28 -- "
            "it means output 2 DOES constrain the sigmoid/baseline after all. Re-measure, and "
            "promote this sabotage into a real gate."
        ),
    )
    assert not np.allclose(broke_rs, base_rs), (
        f"the {sabotage!r} sabotage did not move `replaced_signal` either, so this test "
        "demonstrates nothing. Check the monkeypatch still bites."
    )


def test_the_loop_reads_the_already_modified_signal() -> None:
    """``Remove_PQRS.m:88-89`` anchors each ramp on ``replaced_signal``, mid-mutation.

    Vectorise the loop -- read the anchors from the untouched input instead -- and beats whose
    windows overlap their predecessor's silently change. Assert the difference is real, so the
    "obvious" rewrite cannot land quietly.

    The FPT's blanking windows OVERLAP. At 1 kHz with RR = 100 ms, each beat's window is
    ``[R - round(RR/3), R + (S - R + 50)] = [R - 33, R + 70]``, while the next one starts at
    ``R + 100 - 33 = R + 67`` -- four samples inside its predecessor's ramp. The next beat's
    ``y1`` anchor averages the first ``n1 = 10`` samples of its window, so four of the ten are
    samples the previous beat already overwrote. That is the order-dependence.

    A 100 ms RR is 600 bpm and is exactly the kind of table ``check_small_rr`` exists to prune
    -- which is why a table that has NOT been through it can look like this, and why the three
    ``Remove_*`` functions, which are public and take an FPT from anywhere, can see one.
    """
    from ecgdeli.compat import mround
    from ecgdeli.core.filtering import ecg_baseline_removal

    tight = _fpt(_5=[700.0, 800.0, 900.0, 1000.0], _6=[720.0, 820.0, 920.0, 1020.0])
    ours, _ = remove_pqrs(SIGNAL, FS, tight)

    # The vectorised spelling: anchors read from the ORIGINAL signal.
    _, bl = ecg_baseline_removal(SIGNAL, FS, 750e-3, 0.75)
    _, bl = ecg_baseline_removal(np.ravel(bl), FS, 2, 0.75)
    base = SIGNAL - np.ravel(bl)
    naive = base.copy()
    for i in range(4):
        r_pk = int(tight[i, 5])
        left = int(mround(r_pk / 3)) if i == 0 else int(mround((r_pk - tight[i - 1, 5]) / 3))
        right = int(mround(tight[i, 6] - tight[i, 5] + 50e-3 * FS))
        n1 = int(np.ceil(FS * 10e-3))
        c = 1.0 / (1.0 + np.exp(-np.linspace(-6, 6, left + right + 1)))
        w = base[r_pk - left - 1 : r_pk + right]  # <- from `base`, not from `naive`
        y1, y2 = float(w[:n1].mean()), float(w[w.size - n1 :].mean())
        naive[r_pk - left - 1 : r_pk + right] = (y2 - y1) * c + y1

    assert not np.allclose(ours, naive, rtol=RTOL, atol=ATOL), (
        "reading the sigmoid anchors from the input instead of from the partially-blanked "
        "output made no difference on an overlapping-window FPT. If that is genuinely true "
        "the loop could be vectorised -- but verify it against MATLAB before believing it."
    )


# ==================================================== the four branches no record reaches


def test_the_left_clips_and_the_short_arms_are_reachable_only_synthetically() -> None:
    """★ Name the branches no record reaches, and prove these inputs reach them.

    Measured over all 1849 corpus leads / 28,574 beat-iterations before the sweep was retired:

    ======================================  =====
    branch                                  corpus
    ======================================  =====
    ``remove_pqrs`` left-clip (`:110-119`)      0
    ``remove_pqrs`` S == 0, the 80 ms arm       0
    ``remove_qrs_single`` left-clip (`:97`)     0
    B7b's throw (`:108-112`)                    0
    ======================================  =====

    A corpus sweep cannot see any of them, however large it gets -- they need an FPT no
    detector would ever emit. That is E17's lesson said a fourth time, so this says it out loud
    rather than leaving it to a comment.
    """
    # Left clip: beat 1 carries the R == 0 sentinel, so `R - Remove_L < 1`. It writes
    # intervalSigmoid[i,0] == 1 -- the only branch that can.
    left_clip = _fpt(
        _3=[0, 1460, 2260, 3060],
        _4=[0, 1480, 2280, 3080],
        _5=[0, 1500, 2300, 3100],
        _6=[40, 1520, 2320, 3120],
        _7=[0, 1540, 2340, 3140],
    )
    _, isig = remove_pqrs(SIGNAL, FS, left_clip)
    assert (isig[:, 0] == 1).sum() == 1, "remove_pqrs no longer reaches the left clip"

    # The 80 ms arm: with no S peak, Remove_R is round(80e-3*fs) exactly, rather than a
    # per-beat S - R.
    s_zero = _fpt(
        _3=[660, 1460, 2260, 3060],
        _4=[680, 1480, 2280, 3080],
        _5=[700, 1500, 2300, 3100],
        _7=[740, 1540, 2340, 3140],
    )
    assert np.all(s_zero[:, 6] == 0), "the input no longer carries the S sentinel"
    _, isig = remove_pqrs(SIGNAL, FS, s_zero)
    assert np.all(isig[:, 1] - s_zero[:, 5] == 80), "the 80 ms arm was not taken"

    # remove_qrs_single's left clip, on a NON-last row so it does not throw (see B7b). Beat 2's
    # Remove_L is the PREVIOUS beat's R - QRSon = 1000 - 0, which swamps its own R of 900.
    single_left = _fpt(
        _3=[0, 860, 1960],
        _4=[980, 880, 1980],
        _5=[1000, 900, 2000],
        _6=[1020, 920, 2020],
        _7=[1040, 940, 2040],
    )
    _, isig, _ = remove_qrs_single(SIGNAL, FS, single_left)
    assert isig[1, 0] == 1, "remove_qrs_single no longer reaches the left clip"

    # And the 60 ms arm, which is NOT the 80 ms one -- the difference the twins hide.
    _, isig, _ = remove_qrs_single(SIGNAL, FS, s_zero)
    assert np.all(isig[:, 1] - s_zero[:, 5] == 60), "the 60 ms arm was not taken"


def test_the_twins_sigmoid_spans_are_not_interchangeable() -> None:
    """The one-line difference the two near-identical functions hide from a reader.

    ``remove_pqrs`` evaluates its sigmoid on [-6, 6]; ``remove_qrs_single`` on [-7, 7]. Nothing
    in either source says why, and a factoring that fused the two would have to pick one.
    Pinned as a constant so the fusion cannot happen silently.
    """
    from ecgdeli.core.processing.remove_pqrs import _SIGMOID_SPAN as _PQRS_SPAN
    from ecgdeli.core.processing.remove_qrs_single import _SIGMOID_SPAN as _SINGLE_SPAN
    from ecgdeli.core.processing.remove_qrst import _SIGMOID_SPAN as _QRST_SPAN

    assert _PQRS_SPAN == 6.0
    assert _QRST_SPAN == 6.0
    assert _SINGLE_SPAN == 7.0, (
        "remove_qrs_single's span is no longer 7 -- if the twins were factored together, one "
        "of them now blanks with the other's ramp"
    )


# ============================================================== B7b -- the unguarded read


@pytest.mark.parametrize("door", ["r_zero", "nonmonotone_last"])
def test_b7b_throws_on_both_doors(door: str) -> None:
    """PARITY(B7b). ``:107`` reads ``FPT(i+1,6)`` unguarded; branch 3 at ``:137`` guards it.

    E4 corrected the register once (a single-beat FPT does NOT throw; it needs the R == 0
    sentinel) and stopped one door short. There is a second: for i > 1, ``Remove_L`` is the
    PREVIOUS beat's ``R - QRSon``, so a 0 in column **4** plus a backwards step in the R column
    reaches the left clip on the last row with no sentinel in column 6 anywhere. Both throw.
    """
    doors = {
        "r_zero": np.zeros((1, 13)),
        "nonmonotone_last": _fpt(
            _3=[960, 0, 1460],
            _4=[980, 1980, 1480],
            _5=[1000, 2000, 1500],
            _6=[1020, 2020, 1520],
            _7=[1040, 2040, 1540],
        ),
    }
    with fidelity("matlab"), pytest.raises(MatlabIndexError) as exc:
        remove_qrs_single(SIGNAL, FS, doors[door])
    assert exc.value.identifier == "MATLAB:badsubscript"
    assert isinstance(exc.value, IndexError), "callers who only want IndexError must get it"


def test_b7b_does_not_throw_on_a_real_single_beat() -> None:
    """E4's negative control, and the reason it matters.

    The register originally said the left clip "throws on a single-beat FPT". It does not -- it
    needs the R == 0 sentinel to *reach* the clip at all. A test written against the wrong
    claim would have asserted a throw, seen a clean return, and been "fixed" by weakening the
    assertion -- hiding the real branch for good. So assert the clean return explicitly.
    """
    real_beat = _fpt(_3=[417], _4=[437], _5=[457], _6=[477], _7=[497])
    rs, isig, _insig = remove_qrs_single(SIGNAL, FS, real_beat)
    assert rs.size == SIGNAL.size
    assert isig.shape == (1, 2)


@pytest.mark.parametrize("door", ["r_zero", "nonmonotone_last"])
def test_b7b_fixed_borrows_the_guard_branch_3_already_has(door: str) -> None:
    """The fix is not an invention: ``:137`` is the specification, thirty lines below.

    Contrast B29/B32, where a "fix" would have required inventing behaviour the author never
    wrote. Here the sibling branch already says exactly what to do on the last row -- write
    ``size(replaced_signal,1)``, the end of the record.
    """
    doors = {
        "r_zero": np.zeros((1, 13)),
        "nonmonotone_last": _fpt(
            _3=[960, 0, 1460],
            _4=[980, 1980, 1480],
            _5=[1000, 2000, 1500],
            _6=[1020, 2020, 1520],
            _7=[1040, 2040, 1540],
        ),
    }
    with fidelity("fixed"):
        _, _, insig = remove_qrs_single(SIGNAL, FS, doors[door])
    assert insig[-1, 1] == SIGNAL.size


# ========================================================== B38/B40/B41 -- the edge doors


def test_remove_qrst_throws_on_fewer_than_three_beats() -> None:
    """PARITY(B41). ``:88`` builds an empty Poincare plot; ``:93`` then indexes its 2nd column.

    A live crash path, not a curiosity: ``p_detection.py:305`` calls ``remove_qrst`` with no
    guard, so any lead where detect_qrs finds two beats or fewer takes P detection down
    with it.
    """
    for n_beats in (1, 2):
        fpt = _qrs([1500.0 + 800.0 * i for i in range(n_beats)])
        with pytest.raises(MatlabIndexError) as exc:
            remove_qrst(SIGNAL, FS, fpt)
        assert exc.value.identifier == "MATLAB:badsubscript", f"{n_beats} beat(s)"

    # Three beats is the minimum that survives.
    got, _perc = remove_qrst(SIGNAL, FS, _qrs([1500.0, 2300.0, 3100.0]))
    assert got.size == SIGNAL.size


def test_a_row_vector_corrupts_interval_sigmoid_in_the_only_sibling_that_survives() -> None:
    """PARITY(B38). The same defect, three completely different symptoms.

    All three functions write ``size(replaced_signal,1)`` as the right-clip interval end, and
    all three accept a row vector. But ``remove_pqrs`` dies in its own baseline block (``pchip``
    wants two points along dim 1 and gets one) and ``remove_qrst`` dies writing its first
    window -- so only ``remove_qrs_single``, the one whose baseline block is COMMENTED OUT,
    lives long enough to show the bug: it writes an interval that ends at sample **1**,
    thousands of samples before it starts.
    """
    last = float(SIGNAL.size - 30)  # far enough right to land the final beat in the clip arm
    fpt = _fpt(
        _3=[660, 1460, 2260, last - 40],
        _4=[680, 1480, 2280, last - 20],
        _5=[700, 1500, 2300, last],
        _6=[720, 1520, 2320, last + 20],
        _7=[740, 1540, 2340, last + 40],
    )
    row = SIGNAL[None, :]
    assert row.ndim == 2 and row.shape[0] == 1

    _, isig, _ = remove_qrs_single(row, FS, fpt)
    assert isig[-1, 1] == 1.0, "B38 no longer reproduces: the interval end is not 1"
    assert isig[-1, 0] > isig[-1, 1], "the interval should end before it starts"

    # And the two siblings throw instead, each in its own way.
    for fn, ident in (
        (remove_pqrs, "MATLAB:chckxy:NotEnoughPts"),
        (remove_qrst, "MATLAB:subsassigndimmismatch"),
    ):
        with pytest.raises(MatlabError) as exc:
            fn(row, FS, fpt)
        assert exc.value.identifier == ident


def test_the_right_clip_leaves_the_third_output_nan() -> None:
    """``:125-126``. The right clip is the only branch that leaves ``intervalNotSigmoid`` NaN --
    there is no "next" interval to describe -- and NaN is a **sentinel** there, not a number.

    Across the retired corpus this arm fired 85 times in 1849 leads (0.3%), on an output
    nothing has ever consumed. The count is recorded in the register; the branch is pinned
    here, which is the part that can still be checked.
    """
    last = float(SIGNAL.size - 30)
    fpt = _fpt(
        _3=[660, 1460, 2260, last - 40],
        _4=[680, 1480, 2280, last - 20],
        _5=[700, 1500, 2300, last],
        _6=[720, 1520, 2320, last + 20],
        _7=[740, 1540, 2340, last + 40],
    )
    _, isig, insig = remove_qrs_single(SIGNAL, FS, fpt)

    assert np.isnan(insig[-1]).all(), "the right clip no longer writes the [NaN, NaN] sentinel"
    assert isig[-1, 1] == SIGNAL.size, "a column vector's clip must end at the last sample"
    assert not np.isnan(insig[:-1]).any(), "only the clipped beat may carry the sentinel"


def test_the_single_precision_path_stays_in_single_precision() -> None:
    """PARITY(B40). ``remove_qrst`` is the one sibling with no ``isa(signal,'double')`` cast, so
    a ``single`` input is blanked in single precision throughout.

    What is checkable here is that the path is real: the dtype propagates, and the result is
    **not** the float64 answer rounded down. What is *not* checkable is the quantitative claim
    -- that demoting ``c`` up front lands within one float32 ULP of MATLAB on 8% of the blanked
    samples, and that no operand ordering tried does better. MATLAB's mixed-precision rule
    (``single op double`` -> single) is the opposite of NumPy's, so there is no Python-side
    reference to compare against; only a MATLAB float32 golden could settle it, and that is
    gone. The measurement is recorded in the register instead.
    """
    fpt = _qrs([700.0, 1500.0, 2300.0, 3100.0])
    out32, _ = remove_qrst(SIGNAL.astype(np.float32), FS, fpt)
    out64, _ = remove_qrst(SIGNAL.astype(np.float64), FS, fpt)

    assert out32.dtype == np.float32, "the single-precision input was silently promoted"
    assert not np.array_equal(out32, out64.astype(np.float32)), (
        "blanking in single precision now gives exactly the float64 answer rounded down, so "
        "B40's demotion is a no-op and the deviation note is stale"
    )
    # ...but the two agree to float32 resolution, which is what makes the path a precision
    # quirk rather than a different algorithm.
    np.testing.assert_allclose(out32.astype(np.float64), out64, rtol=1e-6, atol=1e-7)


def test_a_matrix_is_rejected_by_both_siblings_that_check() -> None:
    """``remove_pqrs.py:55`` / ``remove_qrs_single.py:50``: a clean Python ``ValueError``, not a
    MATLAB throw -- MATLAB's own ``isvector`` guard, transliterated. ``remove_qrst`` has no such
    check, which is the other half of B38.
    """
    fpt = _qrs([700.0, 1500.0, 2300.0, 3100.0])
    for fn in (remove_pqrs, remove_qrs_single):
        with pytest.raises(ValueError, match="must be a vector"):
            fn(np.zeros((100, 3)), FS, fpt)


# ================================== remove_qrs_single -- what no longer has ground truth


def test_remove_qrs_single_arithmetic_is_recorded_as_uncovered() -> None:
    """★ The honest note. ``remove_qrs_single``'s sample values are gated by **nothing**.

    The function has no caller anywhere in ``src/`` -- it is upstream dead code, ported anyway
    -- so ``test_regression``'s oracle cannot reach it, not even indirectly. The only numeric
    parity gate it ever had was the Stage-6 MATLAB sweep, and R3a retired the harness that
    produced it. Its third output had no ground truth at all before Stage 6 and has none now.

    Everything above pins its *geometry* -- which branch fires, which index is written, which
    exception is raised. Nothing pins its *arithmetic*: the [-7, 7] span, the R/6 first-beat
    ``Remove_L``, the 60 ms arm, the ``mmedian(S-R)`` else-arm. A change there would be caught
    by no test in this repo.

    That is a real coverage loss and it is recorded rather than implied by a green suite -- the
    same move ``stale_rms_base`` made for detect_qrs. The structural invariant below is what
    can still be checked cheaply; it is not a substitute.
    """
    assert register()["coverage"]["remove_qrs_single_arithmetic"] == "uncovered-but-documented"

    # The complementarity that holds by construction: each gap starts one sample after the ramp
    # that precedes it ends. Needs no MATLAB -- it is a relationship between two outputs.
    fpt = _qrs([700.0, 1500.0, 2300.0, 3100.0])
    _, isig, insig = remove_qrs_single(SIGNAL, FS, fpt)
    np.testing.assert_array_equal(insig[:, 0], isig[:, 1] + 1)
