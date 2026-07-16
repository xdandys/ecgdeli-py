"""Stage 4: ``QRS_Detection`` + ``Check_R_Peaks_Multi``.

**The gate names its table.** Erratum E1: the plan originally quoted R peak ``4482``, which
matches neither of the two tables ECGdeli produces. ``QRS_Detection``'s direct output is
identical to the pipeline's ``FPT_Cell{1}``; ``FPT_MultiChannel`` differs by a sample on most
beats because ``Sync_Beats`` votes across channels, and it is **Stage 5's** gate, not this
one. Every parity test below asserts the direct table.

**The lesson this file is built around** (PORTING-PLAN E11, E14, E17): *a gate that names the
bug it catches has still not been shown to catch it.* So each parity test has a **negative
control** -- an in-tree sabotage of the very thing it claims to pin, run through the same
golden, asserted to go red. The sabotages are not commentary; they execute.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from ecgdeli._errors import MatlabIndexError, MatlabUndefinedError
from ecgdeli._fidelity import fidelity
from ecgdeli._matlab.processing import QRS_Detection
from ecgdeli._matlab.processing._shared import _ratio, qrs_template, zero_crossings
from ecgdeli._matlab.processing.check_r_peaks_multi import Check_R_Peaks_Multi
from ecgdeli.compat import mround
from tests.conftest import (
    ATOL,
    GOLDEN_DIR,
    GOLDEN_FULL_DIR,
    RTOL,
    assert_close,
    assert_fpt_equal,
    register,
)

STAGE4 = GOLDEN_DIR / "stage4"
DEEP = GOLDEN_FULL_DIR / "deep"

#: The five records, one per native sample rate. Nothing here is resampled: Stage 2 found
#: that MATLAB `resample` smooths away the ADC quantisation real bugs live in (E10).
QRS_RECORDS = sorted(p.stem for p in STAGE4.glob("qrs_detection__*.npz"))
CRPM_RECORDS = sorted(p.stem for p in STAGE4.glob("check_r_peaks_multi__*.npz"))

#: Every record the deep sweep produced -- 218 of them, all 12 leads, every checkpoint.
DEEP_RECORDS = sorted(p.name for p in DEEP.iterdir() if p.is_dir()) if DEEP.exists() else []


def _table(g: dict[str, npt.NDArray[Any]], key: str) -> npt.NDArray[np.float64]:
    """A saved FPT. MATLAB's ``[]`` comes back through loadmat as ``(0,0)`` or ``(1,0)``."""
    arr = np.asarray(g[key], dtype=np.float64)
    return arr.reshape(0, 13) if arr.size == 0 else arr


def _leads(g: dict[str, npt.NDArray[Any]]) -> list[int]:
    return [int(v) for v in np.asarray(g["leads"]).ravel()]


def _scalar(g: dict[str, npt.NDArray[Any]], key: str) -> float:
    return float(np.asarray(g[key]).ravel()[0])


# =====================================================================================
# G1 -- the gate. R peaks exactly equal MATLAB's.
# =====================================================================================


@pytest.mark.parametrize("record", QRS_RECORDS)
def test_qrs_detection_matches_the_golden(golden, record: str) -> None:  # type: ignore[no-untyped-def]
    """G1, Tier 1: every column of the FPT, every lead, at 250/257/360/500/1000 Hz."""
    g = golden(f"stage4/{record}")
    fs = _scalar(g, "fs")
    for lead in _leads(g):
        x = np.asarray(g[f"signal_{lead:02d}"], dtype=np.float64).ravel()
        assert_fpt_equal(QRS_Detection(x, fs), _table(g, f"FPT_{lead:02d}"))


def test_the_golden_is_self_consistent(golden) -> None:  # type: ignore[no-untyped-def]
    """E11: a golden must satisfy ``y == f(x)`` for the ``x`` it SHIPS.

    Stage 2 shipped goldens where it did not, and a *correct* port failed them. The check is
    two lines and it is the cheapest test in the suite.
    """
    for record in QRS_RECORDS:
        g = golden(f"stage4/{record}")
        for lead in _leads(g):
            x = np.asarray(g[f"signal_{lead:02d}"], dtype=np.float64).ravel()
            fpt = _table(g, f"FPT_{lead:02d}")
            assert fpt.shape[0] >= 3, f"{record} lead {lead}: golden has too few beats to test"
            r = fpt[:, 5].astype(int)
            assert r.min() >= 1 and r.max() <= x.size, (
                f"{record} lead {lead}: golden R peaks fall outside the signal it ships"
            )


def test_the_gate_asserts_the_fpt_cell_table_not_fpt_multichannel(golden) -> None:  # type: ignore[no-untyped-def]
    """E1. The two tables differ, and the plan once quoted a value from neither.

    ``QRS_Detection``'s direct output must equal the pipeline's ``FPT_Cell{1}`` exactly.
    ``fpt_qrs_only`` is Stage 3's banked ``Annotate_ECG_Multi(..., 'QRS')`` on the bundled
    example, so it carries both tables and can prove the distinction is real.
    """
    g = golden("stage3/fpt_qrs_only")
    cell1 = np.asarray(g["FPT_Cell_01"], dtype=np.float64)
    multi = np.asarray(g["FPT_MultiChannel"], dtype=np.float64)

    # If these were the same table the gate's wording would not matter. They are not.
    assert not np.array_equal(cell1[:, 5], multi[:, 5]), (
        "FPT_Cell{1} and FPT_MultiChannel agree on this record -- the E1 distinction that "
        "this whole gate is worded around would be vacuous, and the fixture is wrong."
    )

    b = golden("stage4/qrs_detection__example10s")
    x = np.asarray(b["signal_01"], dtype=np.float64).ravel()
    got = QRS_Detection(x, _scalar(b, "fs"))
    assert_fpt_equal(got, _table(b, "FPT_01"))


@pytest.mark.slow
@pytest.mark.parametrize("record", DEEP_RECORDS)
def test_qrs_detection_matches_the_deep_sweep(record: str) -> None:
    """G1, Tier 2: all 218 corpus records, every lead. **This is the real validation.**

    Tier 1 is a fast regression net. Parity on one record is a demo; parity on the corpus is
    a port.
    """
    rec = DEEP / record
    if (rec / "ERROR.npz").exists():
        pytest.skip(f"{record}: MATLAB itself threw; the crash goldens cover those paths")
    with np.load(rec / "filtered.npz", allow_pickle=False) as z:
        iso = np.asarray(z["isoline"], dtype=np.float64)
        fs = float(np.asarray(z["fs"]).ravel()[0])

    for lead_dir in sorted(rec.glob("lead*")):
        ckpt = lead_dir / "QRS_Detection" / "QRS_Detection__exit.npz"
        if not ckpt.exists():
            continue
        lead = int(lead_dir.name.removeprefix("lead"))
        with np.load(ckpt, allow_pickle=False) as z:
            want = _table({k: z[k] for k in z.files}, "FPT")
        assert_fpt_equal(QRS_Detection(iso[:, lead - 1], fs), want)


@pytest.mark.slow
@pytest.mark.parametrize("record", DEEP_RECORDS[:12])
def test_the_wavelet_envelope_matches_the_deep_checkpoint(record: str) -> None:
    """Bisect seam. ``Dx`` is where an off-by-one produces R peaks that look *almost* right.

    Debugging that from the final FPT costs hours; from ``@dx_ready`` it costs a minute.
    """
    from ecgdeli._matlab.filtering.ecg_high_low_filter import ECG_High_Low_Filter
    from ecgdeli._matlab.processing.qrs_detection import _wavelet_envelope
    from ecgdeli.compat import mdecimate

    rec = DEEP / record
    if (rec / "ERROR.npz").exists():
        pytest.skip("MATLAB threw on this record")
    with np.load(rec / "filtered.npz", allow_pickle=False) as z:
        iso = np.asarray(z["isoline"], dtype=np.float64)
        fs = float(np.asarray(z["fs"]).ravel()[0])

    ck = rec / "lead01" / "QRS_Detection" / "QRS_Detection__dx_ready.npz"
    if not ck.exists():
        pytest.skip("no @dx_ready checkpoint")
    with np.load(ck, allow_pickle=False) as z:
        want_dx = np.asarray(z["Dx"], dtype=np.float64).ravel()
        want_sig = np.asarray(z["signal"], dtype=np.float64).ravel()
        r = int(np.asarray(z["r"]).ravel()[0]) if "r" in z.files else 1

    sig = ECG_High_Low_Filter(iso[:, 0], fs, 0.5, 30, "B").ravel()
    sig_d = mdecimate(sig, r)
    assert_close(sig_d, want_sig, what=f"{record}: decimated signal")

    Dx, _ = _wavelet_envelope(sig_d, fs / r)
    assert_close(Dx, want_dx, what=f"{record}: Dx")


# =====================================================================================
# G1's negative controls. Six sabotages, one per primitive the gate depends on.
# =====================================================================================


def _example() -> tuple[npt.NDArray[np.float64], float, npt.NDArray[np.float64]]:
    with np.load(STAGE4 / "qrs_detection__example10s.npz", allow_pickle=False) as z:
        return (
            np.asarray(z["signal_01"], dtype=np.float64).ravel(),
            float(np.asarray(z["fs"]).ravel()[0]),
            np.asarray(z["FPT_01"], dtype=np.float64),
        )


def _sabotage(monkeypatch: pytest.MonkeyPatch, patch: str) -> None:
    """Replace one compat primitive with the naive NumPy spelling it exists to prevent."""
    QD = "ecgdeli._matlab.processing.qrs_detection"
    SH = "ecgdeli._matlab.processing._shared"
    import ecgdeli._matlab.processing.qrs_detection as qd

    real_mswt = qd.mswt  # type: ignore[attr-defined]

    if patch == "mdecimate":
        monkeypatch.setattr(f"{QD}.mdecimate", lambda v, r: np.asarray(v)[::r])
    elif patch == "mround":
        monkeypatch.setattr(f"{QD}.mround", lambda v: np.round(np.asarray(v, dtype=np.float64)))
    elif patch == "mstd":
        monkeypatch.setattr(f"{QD}.mstd", lambda v: np.std(np.asarray(v, dtype=np.float64)))
    elif patch == "mquantile":
        monkeypatch.setattr(
            f"{QD}.mquantile",
            lambda v, p: float(np.quantile(np.asarray(v, dtype=np.float64), p)),
        )
    elif patch == "swt_level":

        def off_by_one(v: Any, level: int, wav: Any) -> Any:
            swa, swd = real_mswt(v, level + 1, wav)
            return swa, np.roll(swd, -1, axis=0)  # swd[x-1] now holds what swd[x] held

        monkeypatch.setattr(f"{QD}.mswt", off_by_one)
    elif patch == "iext":
        monkeypatch.setattr(
            f"{SH}.zero_crossings", lambda sig: np.maximum(zero_crossings(sig) - 1, 1)
        )
    else:  # pragma: no cover
        raise AssertionError(f"unknown sabotage {patch!r}")


def _record(name: str, lead: int = 1) -> tuple[npt.NDArray[np.float64], float, npt.NDArray[Any]]:
    with np.load(STAGE4 / f"qrs_detection__{name}.npz", allow_pickle=False) as z:
        return (
            np.asarray(z[f"signal_{lead:02d}"], dtype=np.float64).ravel(),
            float(np.asarray(z["fs"]).ravel()[0]),
            np.asarray(z[f"FPT_{lead:02d}"], dtype=np.float64),
        )


@pytest.mark.parametrize(
    ("what", "patch", "record"),
    [
        # WB = mround(0.05*250) = mround(12.5) -> 13 away-from-zero, 12 banker's. The .5 tie
        # is real at 250 Hz (WB) and at 500 Hz (donoff = mround(12.5)).
        ("mround -> np.round (banker's)", "mround", "qtdb__sel104"),
        ("mround -> np.round (banker's), via donoff", "mround", "ptbxl__00001_hr"),
        # Hazen vs linear: every threshold in the sweep.
        ("mquantile -> numpy default", "mquantile", "qtdb__sel104"),
        # mswt is finest-first; MATLAB's swd(x,:) is swd[x-1].
        ("swd[x-1] -> swd[x]", "swt_level", "example10s"),
        # I_ext = find(...)+1. The +1 is load-bearing, and it bites on EVERY record.
        ("I_ext loses its +1", "iext", "example10s"),
        ("I_ext loses its +1", "iext", "mitdb__106"),
    ],
)
def test_the_fpt_gate_bites(
    monkeypatch: pytest.MonkeyPatch, what: str, patch: str, record: str
) -> None:
    """G1's negative control: each sabotage must turn the **FPT** gate red.

    Note the ``record`` column. It is not decoration -- see
    :func:`test_the_fpt_cannot_see_mdecimate_or_mstd_on_any_record` for why a sabotage has to
    be pointed at the record where its primitive is observable, and what happens when no such
    record exists.
    """
    x, fs, want = _record(record)
    _sabotage(monkeypatch, patch)
    with pytest.raises(AssertionError):
        assert_fpt_equal(QRS_Detection(x, fs), want)


@pytest.mark.parametrize("patch", ["mdecimate", "mstd"])
def test_the_fpt_cannot_see_mdecimate_or_mstd_on_any_record(
    monkeypatch: pytest.MonkeyPatch, patch: str
) -> None:
    """★ **The FPT gate is blind to two of the primitives this stage depends on.**

    Measured, on all five Tier-1 records (250 / 257 / 360 / 500 / 1000 Hz): replacing
    ``mdecimate`` with the naive ``y[::r]``, or ``mstd`` with ``ddof=0``, leaves the FPT
    **bit-identical**. Both reasons are structural, not luck:

    * **mstd.** ``Dx`` is divided by ``std(Dx)`` and every threshold after that is a
      *quantile of Dx* -- so the whole sweep is **scale-invariant** and the ddof simply
      cannot reach the output.
    * **mdecimate.** The wavelet sweep only ever produces a *seed*: ``select_qrs_peaks`` then
      re-derives R, Q and S from the extrema of the **original** signal within +-2*WB
      (+-100 ms). A one-sample phase error in the decimated domain is absorbed whole. And at
      500 Hz ``r == 1`` anyway, while 250/257/360 Hz never decimate at all.

    So a Stage-4 gate built only on the committed FPT goldens would have **passed a port with
    E6's decimate bug in it**, and passed one with the wrong ``ddof``. What pins them is the
    ``@dx_ready`` checkpoint -- which exists only because the deep sweep was fixed and run
    (E20). This test asserts the blindness explicitly, so that nobody later "simplifies" the
    Tier-2 checkpoint tests away believing the FPT covers them.
    """
    for record in QRS_RECORDS:
        name = record.removeprefix("qrs_detection__")
        with np.load(STAGE4 / f"{record}.npz", allow_pickle=False) as z:
            fs = float(np.asarray(z["fs"]).ravel()[0])
            leads = [int(v) for v in np.asarray(z["leads"]).ravel()]
            for lead in leads:
                x = np.asarray(z[f"signal_{lead:02d}"], dtype=np.float64).ravel()
                want = np.asarray(z[f"FPT_{lead:02d}"], dtype=np.float64)

        with pytest.MonkeyPatch.context() as mp:
            _sabotage(mp, patch)
            got = QRS_Detection(x, fs)
        assert np.array_equal(got, want), (
            f"{patch} DID change the FPT on {name} lead {lead}. That is good news -- the FPT "
            "gate is stronger than measured -- but this test now documents a falsehood. "
            "Move the sabotage into test_the_fpt_gate_bites and update PARITY.md."
        )
    del monkeypatch


@pytest.mark.slow
@pytest.mark.parametrize("patch", ["mdecimate", "mstd"])
def test_the_checkpoint_gate_catches_what_the_fpt_cannot(
    monkeypatch: pytest.MonkeyPatch, patch: str
) -> None:
    """...and the ``@dx_ready`` checkpoint **does** catch both. This is the other half.

    Without this, the two primitives above have no gate at all in Stage 4.
    """
    from ecgdeli._matlab.filtering.ecg_high_low_filter import ECG_High_Low_Filter
    from ecgdeli._matlab.processing.qrs_detection import _wavelet_envelope
    from ecgdeli.compat import mdecimate as real_mdecimate

    rec = DEEP / "example10s"
    ck = rec / "lead01" / "QRS_Detection" / "QRS_Detection__dx_ready.npz"
    if not ck.exists():
        pytest.skip("run `make goldens-deep`")
    with np.load(rec / "filtered.npz", allow_pickle=False) as z:
        iso = np.asarray(z["isoline"], dtype=np.float64)
        fs = float(np.asarray(z["fs"]).ravel()[0])
    with np.load(ck, allow_pickle=False) as z:
        want_dx = np.asarray(z["Dx"], dtype=np.float64).ravel()
        want_sig = np.asarray(z["signal"], dtype=np.float64).ravel()
        r = int(np.asarray(z["r"]).ravel()[0])

    sig = ECG_High_Low_Filter(iso[:, 0], fs, 0.5, 30, "B").ravel()

    if patch == "mdecimate":
        naive = np.asarray(sig)[::r]
        assert naive.shape == want_sig.shape
        assert not np.allclose(naive, want_sig, rtol=RTOL, atol=ATOL), (
            "the naive slice matches MATLAB's decimate here -- then E6 has no fixture"
        )
        return

    # mstd: Dx is normalised by std(Dx), so ddof=0 rescales the whole envelope.
    _sabotage(monkeypatch, "mstd")
    sig_d = real_mdecimate(sig, r)
    Dx, _ = _wavelet_envelope(sig_d, fs / r)
    assert not np.allclose(Dx, want_dx, rtol=RTOL, atol=ATOL), (
        "ddof=0 leaves Dx unchanged -- then mstd has no fixture anywhere in Stage 4"
    )


# =====================================================================================
# The traps that no ordinary record reaches.
# =====================================================================================


def test_b7_rms_dx_base_is_never_preallocated(golden) -> None:  # type: ignore[no-untyped-def]
    """G2. B7: a signal under 4 s throws, and it throws at `:186`, not `:156`.

    E19: the crash golden has carried ``stack_line = 186`` since Stage 0 and nobody read it
    -- exactly the E13 pattern. 186 is the FIRST USE (`rms_Dx = threshold(H)*rms_Dx_base`),
    thirty lines below the missing preallocation the register blames.
    """
    crash = golden("crash/B7_short_signal")
    b = golden("stage4/branches")
    assert bool(np.asarray(b["short_3s__threw"]).ravel()[0])

    identifier = str(np.asarray(crash["identifier"]).ravel()[0])
    stack_line = int(np.asarray(crash["stack_line"]).ravel()[0])
    assert identifier == "MATLAB:UndefinedFunction"
    assert stack_line == 186, "E19: the throw is at the first USE, not at the preallocation"

    x = np.asarray(b["short_3s_signal"], dtype=np.float64).ravel()
    fs = _scalar(b, "short_3s_fs")

    with fidelity("matlab"), pytest.raises(MatlabUndefinedError) as exc:
        QRS_Detection(x, fs)
    assert exc.value.identifier == identifier
    assert isinstance(exc.value, NameError), "callers who only want NameError must get it"

    # `fixed` must not merely stop throwing -- it must DETECT. A preallocate-to-zeros "fix"
    # would silence the crash and return garbage, and that is how you tell the two apart.
    with fidelity("fixed"):
        fpt = QRS_Detection(x, fs)
    assert fpt.shape[0] >= 3, "fixed mode silenced B7 without actually detecting anything"
    r = fpt[:, 5]
    assert np.all((r >= 1) & (r <= x.size))
    rr = np.diff(r) / fs
    assert np.all(rr > 0.25), "fixed mode's beats are not physiological"


def test_b7_fixed_routes_into_the_branch_that_already_existed(golden) -> None:  # type: ignore[no-untyped-def]
    """B7's fix is not an invention: `if ~n2` is the author's own "shorter than one block"
    handling, three lines from the bug. `fixed` sets ``n2 = 0`` so a short signal reaches it.

    The 5 s golden is that branch running *legitimately* (n2 == 0 naturally), so it pins what
    the fixed mode routes into -- without it, "fixed mode returns something" is unfalsifiable.
    """
    b = golden("stage4/branches")
    x = np.asarray(b["short_5s_signal"], dtype=np.float64).ravel()
    fs = _scalar(b, "short_5s_fs")
    want = _table(b, "short_5s_FPT")

    # 5 s: n2 == 0 already, so `matlab` mode takes the whole-signal branch legitimately.
    with fidelity("matlab"):
        assert_fpt_equal(QRS_Detection(x, fs), want)

    # `fixed` must reach the SAME branch -- so Q, R and S land on the same samples. It cannot
    # be compared cell-for-cell against the golden, because `fixed` is a single global flag
    # and B26 rides along with B7: the on/off columns move by donoff. Asserting the specific
    # predicted delta is the point; "output differs" would not be a test.
    with fidelity("fixed"):
        got = QRS_Detection(x, fs)
    delta = int(mround(25e-3 * fs)) - int(mround(20e-3 * fs))
    np.testing.assert_array_equal(got[:, 4], want[:, 4], err_msg="Q must not move")
    np.testing.assert_array_equal(got[:, 5], want[:, 5], err_msg="R must not move")
    np.testing.assert_array_equal(got[:, 6], want[:, 6], err_msg="S must not move")
    np.testing.assert_array_equal(got[1:, 3], want[1:, 3] + delta)  # B26 rides along
    np.testing.assert_array_equal(got[:-1, 7], want[:-1, 7] - delta)


def test_rms_dx_base_is_not_cleared_between_repetitions() -> None:
    """G3. Trap 1: ``rms_Dx_base`` survives the three ``j`` repetitions.

    ``NR_vec`` beside it *is* reset (`:156`), which makes the asymmetry look like an
    oversight worth tidying. It is not. ``Tl`` is reassigned from the data at `:230`, so if
    it grows past the record length, ``n2`` goes negative, the block loop does not execute at
    all, and the PREVIOUS repetition's ``rms_Dx_base`` is silently reused. Hoisting the loop
    body into a helper -- the obvious refactor -- re-initialises it and quietly changes the
    algorithm.

    **The one deep golden we had could not see this.** ``example10s/lead01`` has
    ``Tl = [4, 2.328, 2.376]`` and ``n2 = [1, 3, 3]``: Tl *shrinks*, so ``rms_Dx_base`` is
    fully rewritten every pass and a port that cleared it would pass. Hence the assertion is
    on the *structure*: the source is the specification here.
    """
    import ecgdeli._matlab.processing.qrs_detection as qd

    src = Path(qd.__file__).read_text()
    body = src[src.index("for _j in range(_N_REP):") :]
    assert "rms_Dx_base: F64 | None = None" in src, "rms_Dx_base must be declared before the loop"
    assert "rms_Dx_base: F64 | None = None" not in body, (
        "rms_Dx_base is re-initialised INSIDE the repetition loop. MATLAB never clears it, "
        "and Tl can grow past the record length -- at which point the previous repetition's "
        "values are reused. Resetting it here silently changes the algorithm (trap 1), and no "
        "golden on disk would notice."
    )


def test_the_stale_rms_path_is_recorded_one_way_or_the_other() -> None:
    """G3, on real data. Either a corpus record reaches the stale path -- in which case the
    Tier-2 parity test covers it -- or none does, and PARITY.md must say so.

    "Uncovered and unexplained" is not an acceptable end state (PORTING-PLAN §6.2).
    """
    cov = STAGE4 / "coverage.npz"
    if not cov.exists():
        pytest.skip("run `make stage4-coverage`")
    with np.load(cov, allow_pickle=False) as z:
        stale = (
            int(np.asarray(z["QRS_Detection__stale_rms_base"]).ravel()[0])
            if "QRS_Detection__stale_rms_base" in z.files
            else 0
        )
        single = (
            int(np.asarray(z["QRS_Detection__single_block"]).ravel()[0])
            if "QRS_Detection__single_block" in z.files
            else 0
        )

    if stale == 0:
        assert register()["coverage"].get("stale_rms_base") == "uncovered-but-documented", (
            "No corpus record reaches the stale-rms_Dx_base path, so nothing validates it. "
            "That is a legitimate outcome -- but it must be WRITTEN DOWN (tests/register.toml "
            "[coverage].stale_rms_base), not left as a green test that proves nothing."
        )
    # The `if ~n2` single-block branch is the one `fixed` mode routes B7 into, so it must be
    # exercised regardless.
    assert single > 0, "no corpus record takes the `if ~n2` single-block branch"


def test_b32_the_template_comes_back_nan(golden) -> None:  # type: ignore[no-untyped-def]
    """G4. B32: ``Ind_QRS_normal`` comes back EMPTY -> ``quantile([])`` is NaN -> the IQR mask
    is all-false -> ``Template = mean((2WB+1, 0), axis=1)`` is a column of NaN ->
    ``R_type = sign(NaN) = NaN`` -> ``if R_type >= 0`` at `:352` is **FALSE** -> every
    biphasic beat silently takes the **negative** arm, whatever the lead's real polarity.

    **The fixture is a real record, and that changed what the bug is.** A synthetic short cut
    would have taught us "B32 = fewer than 5 beats". It is not: ``Ind_QRS_normal`` is also
    empty whenever the Poincare test rejects all but two beats, and on an *irregular rhythm*
    that happens with a full complement of them. The corpus tally counts **203 leads** with a
    NaN ``R_type``. This fixture is EDB e0108 lead 2 -- ST-T database, 250 Hz, irregular.
    """
    b = golden("stage4/branches")
    x = np.asarray(b["nantemplate_signal"], dtype=np.float64).ravel()
    fs = _scalar(b, "nantemplate_fs")
    fpt = _table(b, "nantemplate_FPT")

    assert_fpt_equal(QRS_Detection(x, fs), fpt)

    # And the mechanism itself, directly -- on MATLAB's own beats.
    from ecgdeli._matlab.filtering.ecg_high_low_filter import ECG_High_Low_Filter

    sig = ECG_High_Low_Filter(x, fs, 0.5, 30, "B").ravel()
    _, R_type = qrs_template(sig, fpt[:, 5], int(mround(0.05 * fs)))
    assert np.isnan(R_type), "B32: R_type must be NaN, not a polarity"
    assert fpt.shape[0] >= 5, (
        "this fixture is supposed to show that B32 is NOT merely a 'fewer than 5 beats' bug"
    )


def test_the_b32_obvious_fix_would_move_r_peaks(  # type: ignore[no-untyped-def]
    golden, monkeypatch: pytest.MonkeyPatch
) -> None:
    """G4's negative control.

    The tempting fix -- fall back to *all* beats when no beat is rhythmically normal -- is an
    invention: `:323` already has an ``isempty(QRS_Matrix_selected)`` guard and the author
    did not extend it to an empty ``QRS_Matrix``. This proves the NaN path is load-bearing:
    "fixing" it changes the answer, so it cannot be waved through as cosmetic.
    """
    b = golden("stage4/branches")
    x = np.asarray(b["nantemplate_signal"], dtype=np.float64).ravel()
    fs = _scalar(b, "nantemplate_fs")
    want = _table(b, "nantemplate_FPT")

    def guarded(sig: Any, R_Synced: Any, WB: int) -> tuple[Any, float]:
        template, R_type = qrs_template(sig, R_Synced, WB)
        if np.isnan(R_type):
            return template, 1.0  # the "obvious" repair: assume a positive dominant QRS
        return template, R_type

    monkeypatch.setattr("ecgdeli._matlab.processing._shared.qrs_template", guarded)
    with pytest.raises(AssertionError):
        assert_fpt_equal(QRS_Detection(x, fs), want)


def test_g5_the_amplitude_ratio_is_ieee_not_an_exception() -> None:
    """G5. Trap 3: `:351` divides amplitudes unguarded, and 0.0 is a possible extremum.

    MATLAB yields Inf/NaN and the comparison is simply false. Python's ``/`` raises.
    """
    assert _ratio(1.0, 0.0) == float("inf")
    assert np.isnan(_ratio(0.0, 0.0))
    assert _ratio(0.0, 1.0) == 0.0
    # And the consequence the cascade depends on:
    assert not (np.nan > 2 / 5), "NaN must compare false, or the biphasic test misfires"

    # The negative control: the naive spelling.
    with pytest.raises(ZeroDivisionError):
        _ = 1.0 / 0.0


def test_g6_a_single_region_does_not_enter_the_merge_loop() -> None:
    """G6. Trap 5: MATLAB's ``min([])`` is ``[]`` and ``while []`` is false.

    NumPy raises on an empty reduction, so the guard has to be explicit -- and a port that
    forgets it dies on any lead with one detected region.
    """
    # One region: two boundaries, so Bound_A[1:] is empty.
    Bound_A = np.array([100.0])
    Bound_B = np.array([120.0])
    fs = 500.0

    # The port's guard, transcribed. The naive version is the negative control below.
    entered = Bound_A.size >= 2
    assert not entered

    with pytest.raises(ValueError, match="zero-size array"):
        _ = ((Bound_A[1:] - Bound_B[:-1]) / fs).min()


def test_g7_the_h20_fallback_is_reachable_but_inconsequential(golden) -> None:  # type: ignore[no-untyped-def]
    """G7. `:182-184`: if no threshold settles the region count, the sweep runs all twenty
    steps and falls back to ``threshold(mt)`` -- the one that produced the largest DROP.

    The corpus tally says this fires on **0 of 219 records**, and "we didn't reach it" is not
    an answer to "is it dead?". So MATLAB was asked directly, with the instrumented tree:

    * a **healthy** lead reaches only **H = 2** — the region count plateaus immediately and
      the sweep breaks;
    * a **linear ramp** reaches **H = 20** — it yields at most one region at every threshold,
      so the degenerate ``continue`` fires nineteen times and the loop never breaks.

    So the branch is **reachable**. But on the ramp ``Bound_A`` is empty at H = 20 too, so
    which threshold the fallback picks cannot change the outcome — and the ramp goes on to
    throw B3 regardless. **The branch is live and its value is inconsequential wherever it is
    reached.** That is a fact about the algorithm, and it belongs in the register rather than
    in a green test that proves nothing.
    """
    h = golden("stage4/h20")
    assert int(np.asarray(h["healthy__maxH"]).ravel()[0]) == 2, (
        "a healthy lead must break out of the sweep almost immediately"
    )
    assert int(np.asarray(h["ramp__maxH"]).ravel()[0]) == 20, (
        "the ramp must run the sweep to H=20 -- otherwise the branch has no fixture at all "
        "and would be undocumented dead code"
    )

    # The port takes the same path: the ramp still ends in B3, exactly as MATLAB does.
    x = np.asarray(h["ramp_signal"], dtype=np.float64).ravel()
    with fidelity("matlab"), pytest.raises(MatlabIndexError):
        QRS_Detection(x, _scalar(h, "fs"))


def test_g8_a_power_of_two_length_doubles_the_extension(golden) -> None:  # type: ignore[no-untyped-def]
    """G8. Trap 7: ``nextpow2`` returns the EXPONENT, so ``log2(n) == nextpow2(n)`` is true
    exactly when ``n`` is a power of two -- and then ``l`` doubles. Read as "the next power
    of two", the branch looks like a tautology and dead. It is neither.
    """
    b = golden("stage4/branches")
    x = np.asarray(b["pow2_signal"], dtype=np.float64).ravel()
    fs = _scalar(b, "pow2_fs")
    assert x.size == 8192, "the fixture must be an exact power of two"
    assert_fpt_equal(QRS_Detection(x, fs), _table(b, "pow2_FPT"))

    # The negative control, on the arithmetic itself.
    n = 8192
    exponent = int(np.ceil(np.log2(n)))
    correct = 2 ** (exponent + 1) if float(np.log2(n)) == exponent else 2**exponent
    naive = 2 ** int(np.ceil(np.log2(n)))
    assert correct == 16384
    assert naive == 8192
    assert correct != naive, "the branch is a no-op and this test proves nothing"


def test_a_flat_lead_warns_and_returns_empty(golden) -> None:  # type: ignore[no-untyped-def]
    """A dead lead is not an error. MATLAB warns and hands back ``[]`` -- pinned by
    ``crash/flat_lead.npz``, whose ``threw`` field is 0.
    """
    crash = golden("crash/flat_lead")
    assert not bool(np.asarray(crash["threw"]).ravel()[0])
    assert bool(np.asarray(crash["result_isempty"]).ravel()[0])

    b = golden("stage4/branches")
    assert not bool(np.asarray(b["flat__threw"]).ravel()[0])
    x = np.asarray(b["flat_signal"], dtype=np.float64).ravel()
    with pytest.warns(UserWarning, match="too small to process"):
        fpt = QRS_Detection(x, _scalar(b, "flat_fs"))
    assert fpt.shape == (0, 13)


def test_g15_b3_throws_up_through_qrs_detection(golden) -> None:  # type: ignore[no-untyped-def]
    """G15. Trap 14: a lead on which no region survives the 5-250 ms length filter leaves
    ``R_Cell{j}`` empty for all three repetitions, so nothing clears the 2-of-3 vote and
    **B3 throws from inside QRS_Detection** -- ``Sync_R_Peaks.m:123``.

    Stage 3 pinned B3 by calling ``Sync_R_Peaks`` directly. Nothing pinned it *through* its
    only real caller, which is where a user would actually meet it.

    MEASURED: a linear ramp does it (``MATLAB:badsubscript`` at ``Sync_R_Peaks:123``).
    Sinusoids do not -- 1 Hz and 3 Hz both yield 17-18 "beats". The fixture had to be found,
    not assumed.
    """
    b = golden("stage4/branches")
    x = np.asarray(b["noregion_signal"], dtype=np.float64).ravel()
    fs = _scalar(b, "noregion_fs")

    assert bool(np.asarray(b["noregion__threw"]).ravel()[0])
    identifier = str(np.asarray(b["noregion__identifier"]).ravel()[0])
    stack = str(np.asarray(b["noregion__stack_name"]).ravel()[0])
    assert identifier == "MATLAB:badsubscript"
    assert stack == "Sync_R_Peaks", "the throw must come from Sync_R_Peaks, not QRS_Detection"

    with fidelity("matlab"), pytest.raises(MatlabIndexError) as exc:
        QRS_Detection(x, fs)
    assert exc.value.identifier == identifier

    # `fixed` gives Sync_R_Peaks the guard both its siblings already have (Stage 3's B3 fix),
    # and it reaches all the way up through QRS_Detection.
    with fidelity("fixed"), pytest.warns(UserWarning, match="No QRS complexes"):
        fpt = QRS_Detection(x, fs)
    assert fpt.shape == (0, 13)


def test_the_too_few_beats_exit(golden) -> None:  # type: ignore[no-untyped-def]
    """``QRS_Detection:284``: regions were found, but fewer than 3 beats survived -> ``[]``.

    ``audit_goldens.py`` listed ``QRS_Detection@exit_too_few`` as "covered by crash goldens".
    It was not -- only ``@exit_flat`` was. This is that golden.
    """
    b = golden("stage4/branches")
    assert not bool(np.asarray(b["toofew__threw"]).ravel()[0])
    x = np.asarray(b["toofew_signal"], dtype=np.float64).ravel()
    with pytest.warns(UserWarning, match="Too little QRS"):
        fpt = QRS_Detection(x, _scalar(b, "toofew_fs"))
    assert fpt.shape == (0, 13)


# =====================================================================================
# B4, B5, B26 -- each with a fixture that triggers exactly one of them.
# =====================================================================================


def test_b4_qrs_region_is_built_before_the_trim() -> None:
    """G9. B4: ``QRS_region`` is built from the UNTRIMMED ``R_Synced`` at `:271` and then
    indexed with TRIMMED row numbers -- so if the head trim drops *k* beats, beat *i* is
    delineated inside beat *(i+k)*'s search window.

    The shared block takes ``R_Synced`` and ``QRS_region`` as **independent** arguments for
    exactly this reason. Fuse them and the bug is silently fixed.
    """
    import inspect

    from ecgdeli._matlab.processing._shared import select_qrs_peaks

    sig = inspect.signature(select_qrs_peaks)
    assert "R_Synced" in sig.parameters and "QRS_region" in sig.parameters, (
        "B4 is only expressible while these are two arguments. Deriving QRS_region from "
        "R_Synced inside the helper fixes the bug and destroys the parity gate."
    )


@pytest.mark.slow
def test_b4_fires_somewhere_in_the_corpus_and_we_match_it_there() -> None:
    """G9, on real data. The tally counts, from MATLAB's own ``@qrs_vectors`` checkpoint,
    the leads where ``QRS_region`` has more rows than ``RPOS_vector`` -- i.e. where B4 fired.
    """
    cov = STAGE4 / "coverage.npz"
    if not cov.exists():
        pytest.skip("run `make stage4-coverage`")
    with np.load(cov, allow_pickle=False) as z:
        fired = int(np.asarray(z["QRS_Detection__b4_trim"]).ravel()[0])
        crpm = (
            int(np.asarray(z["Check_R_Peaks_Multi__b4_trim"]).ravel()[0])
            if "Check_R_Peaks_Multi__b4_trim" in z.files
            else 0
        )
    assert fired > 0, "no corpus lead triggers the B4 trim -- the bug has no fixture"
    assert crpm == 0, (
        "Check_R_Peaks_Multi shows a QRS_region/RPOS length mismatch. It builds them "
        "consistently and cannot have B4; if this fires, the tally is measuring the wrong thing."
    )


def test_b26_donoff_is_25ms_here_and_20ms_there(golden) -> None:  # type: ignore[no-untyped-def]
    """G11. B26: ``donoff`` is the ONE line that differs inside the 150-line shared block --
    25 ms in ``QRS_Detection.m:428``, 20 ms in ``Check_R_Peaks_Multi.m:237``. Both comments
    say 20 ms.

    Isolated at the *shared-block* level, deliberately. Comparing the two functions
    end-to-end would not isolate it: their pre-filters differ, so Q and S move too.
    """
    from ecgdeli._matlab.processing._shared import select_qrs_peaks

    g = golden("stage4/qrs_detection__example10s")
    fs = _scalar(g, "fs")
    x = np.asarray(g["signal_01"], dtype=np.float64).ravel()
    fpt = _table(g, "FPT_01")

    from ecgdeli._matlab.filtering.ecg_high_low_filter import ECG_High_Low_Filter

    sig = ECG_High_Low_Filter(x, fs, 0.5, 30, "B").ravel()
    R = fpt[:, 5]
    WB = int(mround(0.05 * fs))
    region = np.column_stack([R - WB, R + WB])

    on25, q25, r25, s25, off25 = select_qrs_peaks(sig, R, region, WB, int(mround(25e-3 * fs)))
    on20, q20, r20, s20, off20 = select_qrs_peaks(sig, R, region, WB, int(mround(20e-3 * fs)))

    delta = int(mround(25e-3 * fs)) - int(mround(20e-3 * fs))
    assert delta > 0

    # Q, R and S are untouched by donoff. Only the on/off boundaries move, by exactly delta
    # -- except at the two clamped ends.
    np.testing.assert_array_equal(q25, q20)
    np.testing.assert_array_equal(r25, r20)
    np.testing.assert_array_equal(s25, s20)
    np.testing.assert_array_equal(on25[1:], on20[1:] - delta)
    np.testing.assert_array_equal(off25[:-1], off20[:-1] + delta)


def test_b26_fixed_moves_only_the_on_off_columns(golden) -> None:  # type: ignore[no-untyped-def]
    """B26's `fixed` branch: 20 ms, agreeing with both comments and with the sibling file.

    Columns 4 and 8 must move; 5, 6 and 7 must not. "Output differs" would not be a test --
    all four Stage-4 fixes sit behind one global flag, so each must assert its own delta.
    """
    g = golden("stage4/qrs_detection__example10s")
    fs = _scalar(g, "fs")
    x = np.asarray(g["signal_01"], dtype=np.float64).ravel()
    strict = _table(g, "FPT_01")

    with fidelity("fixed"):
        fixed = QRS_Detection(x, fs)

    assert fixed.shape == strict.shape
    delta = int(mround(25e-3 * fs)) - int(mround(20e-3 * fs))
    np.testing.assert_array_equal(fixed[:, 4], strict[:, 4], err_msg="Q must not move")
    np.testing.assert_array_equal(fixed[:, 5], strict[:, 5], err_msg="R must not move")
    np.testing.assert_array_equal(fixed[:, 6], strict[:, 6], err_msg="S must not move")
    # QRSon moves later by delta; QRSoff moves earlier by delta. The first/last are clamped.
    np.testing.assert_array_equal(fixed[1:, 3], strict[1:, 3] + delta)
    np.testing.assert_array_equal(fixed[:-1, 7], strict[:-1, 7] - delta)


# =====================================================================================
# Check_R_Peaks_Multi -- which had no ground truth of any kind before this stage.
# =====================================================================================


@pytest.mark.parametrize("record", CRPM_RECORDS)
@pytest.mark.parametrize("case", ["qrs_only", "pqrst", "jittered", "short_rr", "vicinity"])
def test_check_r_peaks_multi_matches_the_golden(golden, record: str, case: str) -> None:  # type: ignore[no-untyped-def]
    """G12/G13 parity. Five input FPTs, because the five things that distinguish this
    function from ``QRS_Detection`` are each invisible to at least one of them.
    """
    g = golden(f"stage4/{record}")
    fs = _scalar(g, "fs")
    x = np.asarray(g["signal"], dtype=np.float64).ravel()
    src = "qrs_only" if case == "vicinity" else case
    fpt_in = _table(g, f"in_{src}")
    want = _table(g, f"out_{case}")

    if case == "vicinity":
        got = Check_R_Peaks_Multi(x, fs, fpt_in, _scalar(g, "vicinity"))
    else:
        got = Check_R_Peaks_Multi(x, fs, fpt_in)
    assert_fpt_equal(got, want)


def test_g12_check_r_peaks_multi_preserves_the_other_columns(golden) -> None:  # type: ignore[no-untyped-def]
    """G12. It rewrites columns 4-8 and leaves 1-3 and 9-13 alone -- ``QRS_Detection`` builds
    a fresh zeros table instead.

    **The fixture must be a PQRST table.** On a QRS-only FPT every other column is already 0
    and "they survived" is vacuously true -- E17, one more time.
    """
    g = golden("stage4/check_r_peaks_multi__example10s")
    fpt_in = _table(g, "in_pqrst")

    other = [0, 1, 2, 8, 9, 10, 11, 12]
    assert np.any(fpt_in[:, other] != 0), (
        "the PQRST fixture has no non-zero P/T columns, so this test cannot fail"
    )

    got = Check_R_Peaks_Multi(
        np.asarray(g["signal"], dtype=np.float64).ravel(), _scalar(g, "fs"), fpt_in
    )
    np.testing.assert_array_equal(
        got[:, other],
        fpt_in[:, other],
        err_msg="Check_R_Peaks_Multi must leave the P and T columns exactly as it found them",
    )
    assert_fpt_equal(got, _table(g, "out_pqrst"))


def test_g13_check_r_peaks_multi_does_not_prune_short_rr(golden) -> None:  # type: ignore[no-untyped-def]
    """G13. ``QRS_Detection:475`` prunes RR < 250 ms; this function has no prune at all, so
    the row count is invariant.

    Needs an FPT that *has* a short RR, or "nothing was removed" is vacuously true.
    """
    g = golden("stage4/check_r_peaks_multi__example10s")
    fs = _scalar(g, "fs")
    fpt_in = _table(g, "in_short_rr")

    rr = np.diff(fpt_in[:, 5]) / fs
    assert rr.min() < 0.25, "the fixture has no sub-250 ms RR, so this test cannot fail"

    got = Check_R_Peaks_Multi(np.asarray(g["signal"], dtype=np.float64).ravel(), fs, fpt_in)
    assert got.shape[0] == fpt_in.shape[0], "Check_R_Peaks_Multi must never remove a beat"
    assert_fpt_equal(got, _table(g, "out_short_rr"))


@pytest.mark.parametrize(
    ("case", "sig_key", "fpt_key"),
    [
        # The realistic one: reuse an FPT after cropping the signal. Every beat in the
        # second half now sits past the end.
        ("crpm_oob_crop", "oob_crop_signal", "oob_crop_FPT"),
        # A badly labelled table with all beats packed into the first 20 samples: an
        # interior beat then has R - WB < 1.
        ("crpm_oob_head", "oob_signal", "oob_packed_head_FPT"),
        ("crpm_oob_tail", "oob_signal", "oob_packed_tail_FPT"),
    ],
)
def test_g14_b33_the_template_window_runs_off_the_edge(  # type: ignore[no-untyped-def]
    golden, case: str, sig_key: str, fpt_key: str
) -> None:
    """G14. B33: neither function clamps the +-WB template window (`:315` / `:124`).

    ``Check_R_Peaks_Multi`` clamps neither end and takes a **caller-supplied** FPT, so a beat
    within WB of an edge indexes off the signal and MATLAB throws ``MATLAB:badsubscript``.

    **Two fixtures I wrote first did NOT reach it, and that is the finding.** Moving beat 2,
    or beat *end-1*, to the signal edge does nothing: ``Ind_QRS_normal`` is ``find(index)+1``
    trimmed by ``(2:end-1)``, and since the survivor list is sorted ascending, beat 2 is
    always its first entry and beat nR-1 always its last -- so the trim always drops both.
    The template can only ever read beats 3..nR-2. Reaching B33 needs an *interior* beat at
    an edge, which is why all three fixtures below are shaped the way they are.
    """
    b = golden("stage4/branches")
    x = np.asarray(b[sig_key], dtype=np.float64).ravel()
    fs = _scalar(b, "oob_fs" if sig_key == "oob_signal" else "oob_crop_fs")
    fpt_in = _table(b, fpt_key)

    assert bool(np.asarray(b[f"{case}__threw"]).ravel()[0])
    identifier = str(np.asarray(b[f"{case}__identifier"]).ravel()[0])
    message = str(np.asarray(b[f"{case}__message"]).ravel()[0])
    stack_line = int(np.asarray(b[f"{case}__stack_line"]).ravel()[0])
    assert identifier == "MATLAB:badsubscript"
    assert stack_line == 124, "B33's throw is the template window at Check_R_Peaks_Multi:124"

    with pytest.raises(MatlabIndexError) as exc:
        Check_R_Peaks_Multi(x, fs, fpt_in)
    assert exc.value.identifier == identifier
    assert isinstance(exc.value, IndexError), "callers who only want IndexError must get it"
    # MATLAB distinguishes the two failure directions, and so must we: running off the FRONT
    # is "indices must be positive", running off the BACK is "index exceeds".
    assert exc.value.matlab_message == message


def test_b33_has_no_fixed_branch_and_parity_says_why() -> None:
    """B33 is replicated, not fixed -- and that decision has to be written down.

    ``fixed`` mode's B5 repair removes ``QRS_Detection``'s instance for free (the tail beats
    whose window overruns are exactly the ones B5 was meant to trim). The
    ``Check_R_Peaks_Multi`` instance stays, because clamping there would be an invention:
    nothing in the source says what the template should do with a beat that has no window.
    """
    assert register()["bugs"].get("B33") == "replicated", (
        "B33 must be in the register as replicated (tests/register.toml [bugs].B33) "
        "before it can be replicated"
    )


def test_check_r_peaks_multi_too_few_beats(golden) -> None:  # type: ignore[no-untyped-def]
    """The <3-beat guard fires BEFORE anything is built -- unlike ``QRS_Detection``'s, which
    sits after ``QRS_region`` and the FPT have been allocated.
    """
    b = golden("stage4/branches")
    x = np.asarray(b["oob_signal"], dtype=np.float64).ravel()
    fs = _scalar(b, "oob_fs")
    fpt_in = _table(b, "twobeat_FPT")
    assert fpt_in.shape[0] == 2

    assert not bool(np.asarray(b["crpm_two_beats__threw"]).ravel()[0])
    with pytest.warns(UserWarning, match="Too little QRS"):
        got = Check_R_Peaks_Multi(x, fs, fpt_in)
    assert got.shape == (0, 13)


@pytest.mark.slow
@pytest.mark.parametrize("record", DEEP_RECORDS)
def test_check_r_peaks_multi_matches_the_deep_sweep(record: str) -> None:
    """Tier 2 for ``Check_R_Peaks_Multi``: all 218 records, every lead, driven exactly as
    ``Annotate_ECG_Multi.m:100`` drives it.
    """
    rec = DEEP / record
    crpm = rec / "crpm.npz"
    if not crpm.exists() or (rec / "ERROR.npz").exists():
        pytest.skip(f"{record}: no crpm golden")
    with np.load(rec / "filtered.npz", allow_pickle=False) as z:
        iso = np.asarray(z["isoline"], dtype=np.float64)
        fs = float(np.asarray(z["fs"]).ravel()[0])
    with np.load(crpm, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}

    fpt_mc = _table(d, "FPT_MC_qrs")
    if fpt_mc.shape[0] < 3:
        pytest.skip(f"{record}: fewer than 3 synced beats")

    outs = sorted(k for k in d if k.startswith("CRPM_Cell__"))
    assert outs, f"{record}: crpm golden has no per-lead outputs"
    for lead, key in enumerate(outs, start=1):
        want = np.asarray(d[key], dtype=np.float64)
        if want.size == 0:
            # MATLAB threw on this lead (B33) -- the driver caught it and recorded the
            # identifier. The port must throw for the same reason.
            with pytest.raises(MatlabIndexError):
                Check_R_Peaks_Multi(iso[:, lead - 1], fs, fpt_mc)
            continue
        assert_fpt_equal(Check_R_Peaks_Multi(iso[:, lead - 1], fs, fpt_mc), want)


# =====================================================================================
# The 'peaksQRS' branch, and the mute option that cannot be spelled.
# =====================================================================================


@pytest.mark.parametrize("record", QRS_RECORDS)
def test_peaks_qrs_branch_matches_the_golden(golden, record: str) -> None:  # type: ignore[no-untyped-def]
    """G16. Nothing in ECGdeli calls ``QRS_Detection(..., 'peaksQRS')``, so these are the
    only goldens that branch will ever have -- after 2026-08-03 it is permanently
    unvalidatable, the same class of risk as ``findpeaks``-with-options.
    """
    g = golden(f"stage4/{record}")
    fs = _scalar(g, "fs")
    for lead in _leads(g):
        x = np.asarray(g[f"signal_{lead:02d}"], dtype=np.float64).ravel()
        assert_fpt_equal(QRS_Detection(x, fs, "peaksQRS"), _table(g, f"FPT_peaks_{lead:02d}"))


def test_the_peaks_qrs_branch_is_actually_a_different_branch(golden) -> None:  # type: ignore[no-untyped-def]
    """G16's negative control: the 'peaksQRS' fixture must be able to tell the branches apart.

    **And on lead 1 it cannot.** Measured: on the bundled record's lead 1 -- a clean,
    dominantly-positive QRS -- ``'peaksQRS'`` returns a table **identical** to the default
    path, because the plain maximum inside the region *is* the extremum the dominant-type
    template picks, and the adjacent minima *are* Q and S. So a 'peaksQRS' test written on
    lead 1 would pass against a port that never implemented the branch at all.

    It separates on **aVR** (lead 4), where the dominant QRS is negative: the default path
    follows ``R_type < 0`` to the minimum, and ``'peaksQRS'`` takes the plain maximum. All
    five QRS columns then differ. That is the fixture the parametrized test above needs, and
    it is why ``gen_stage4_goldens.m`` banks lead 4 as well as lead 1.
    """
    g = golden("stage4/qrs_detection__example10s")

    lead1_same = np.array_equal(_table(g, "FPT_01"), _table(g, "FPT_peaks_01"))
    assert lead1_same, (
        "'peaksQRS' now differs from the default on lead 1. Good news, but this test "
        "documents the opposite -- re-measure and rewrite it rather than deleting it."
    )

    default4 = _table(g, "FPT_04")
    peaks4 = _table(g, "FPT_peaks_04")
    assert not np.array_equal(default4, peaks4), (
        "'peaksQRS' produced the same table as the default path on aVR too -- then NO fixture "
        "separates the two branches and the 'peaksQRS' parity test is vacuous."
    )
    # It is not a one-column accident: the whole QRS block moves.
    for col in (3, 4, 5, 6, 7):
        assert not np.array_equal(default4[:, col], peaks4[:, col])


def test_b24_the_mute_option_cannot_be_spelled(golden) -> None:  # type: ignore[no-untyped-def]
    """B24: ``size(varargin,1) == 2`` is never true for a 1xN cell, so the *documented*
    ``'mute'`` spelling is dead. ``'m'`` works -- and, reading from ``varargin{1}``, it also
    rules out combining muting with ``'peaksQRS'``.
    """
    g = golden("stage4/qrs_detection__example10s")
    fs = _scalar(g, "fs")
    x = np.asarray(g["signal_01"], dtype=np.float64).ravel()

    # 'm' mutes; MATLAB's table is identical either way, because mute only gates `disp`.
    assert_fpt_equal(QRS_Detection(x, fs, "m"), _table(g, "FPT_mute_01"))
    assert_fpt_equal(QRS_Detection(x, fs, "m"), _table(g, "FPT_01"))
    # 'mute' is not an error; it is simply ignored, and it is not 'peaksQRS' either.
    assert_fpt_equal(QRS_Detection(x, fs, "mute"), _table(g, "FPT_01"))


# =====================================================================================
# G17 -- the coverage tripwire, and the mat2npz landmine.
# =====================================================================================


def test_the_stage4_goldens_reach_every_branch(golden) -> None:  # type: ignore[no-untyped-def]
    """G17. **"We have goldens for f" and "our goldens exercise f's interesting branch" are
    different claims, and only the second is worth anything.**

    Counted by ``tools/matlab/tally_stage4.py`` from MATLAB's OWN checkpoints across all 218
    records -- never from the port, which would make it circular. The counters are committed,
    so they outlive the licence.
    """
    g = golden("stage4/coverage")
    required = [
        "QRS_Detection__rtype_pos",
        "QRS_Detection__rtype_neg",
        "QRS_Detection__biph_from_max",
        "QRS_Detection__biph_from_min",
        "QRS_Detection__positive",
        "QRS_Detection__negative",
        "QRS_Detection__mw_shape",
        "QRS_Detection__nan_template",  # B32 -- 203 leads
        "QRS_Detection__single_block",  # the `if ~n2` branch that `fixed` routes B7 into
        "QRS_Detection__rr_prune",
        "QRS_Detection__b4_trim",  # 166 leads
        "Check_R_Peaks_Multi__positive",
        "Check_R_Peaks_Multi__negative",
    ]
    zero = [k for k in required if k not in g or int(np.asarray(g[k]).ravel()[0]) == 0]
    assert not zero, (
        f"these Stage-4 branches never fired anywhere in the corpus: {zero}. "
        "Each is a branch the port is free to get wrong and no golden would notice. "
        "Give it a fixture, or record it in PARITY.md as unreachable (PORTING-PLAN E17)."
    )

    # The other direction. `Check_R_Peaks_Multi` builds QRS_region straight off FPT(:,6) and
    # never trims, so it CANNOT have B4. If this ever fires, the tally is measuring the wrong
    # thing and every count above is suspect.
    crpm_b4 = (
        int(np.asarray(g["Check_R_Peaks_Multi__b4_trim"]).ravel()[0])
        if "Check_R_Peaks_Multi__b4_trim" in g
        else 0
    )
    assert crpm_b4 == 0, (
        "Check_R_Peaks_Multi reports a QRS_region/RPOS length mismatch. It has no B4 by "
        "construction, so the tally is measuring the wrong thing."
    )


@pytest.mark.slow
def test_the_synced_checkpoint_flattens_the_3x3_cell_row_major() -> None:
    """B10's landmine -- in the *golden*, not the code.

    ``cell(3)`` is a 3x3 cell array with six empty slots, and ``mat2npz`` flattens it
    **row-major**. So the three real ``FPT_Cell`` tables sit at ``__000``, ``__003`` and
    ``__006`` -- and a test that reads ``__000..__002`` silently picks up two ``(1,0)``
    empties and passes on nothing at all.
    """
    ck = DEEP / "example10s" / "lead01" / "QRS_Detection" / "QRS_Detection__synced.npz"
    if not ck.exists():
        pytest.skip("run `make goldens-deep`")
    with np.load(ck, allow_pickle=False) as z:
        cells = {k: np.asarray(z[k]) for k in z.files if k.startswith("FPT_Cell__")}

    assert len(cells) == 9, "cell(3) is 3x3; if this is 3, B10 has been silently fixed upstream"
    real = [k for k, v in cells.items() if v.size > 0]
    assert real == ["FPT_Cell__000", "FPT_Cell__003", "FPT_Cell__006"], (
        f"the three populated cells are at {real}, not 000/003/006 -- any test reading "
        "__000..__002 would be comparing against empty arrays"
    )
    for k in ("FPT_Cell__001", "FPT_Cell__002"):
        assert cells[k].size == 0


# =====================================================================================
# Unit checks on the shared block.
# =====================================================================================


def test_zero_crossings_is_one_based_and_asymmetric() -> None:
    """`:299`. ``find(...)+1``, and note the ``>=0``/``<0`` asymmetry MATLAB writes."""
    # A simple peak at index 3 (1-based).
    x = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
    assert zero_crossings(x).tolist() == [3]

    # A valley at 3.
    assert zero_crossings(-x).tolist() == [3]

    # Too short to have an interior extremum.
    assert zero_crossings(np.array([1.0, 2.0])).size == 0
