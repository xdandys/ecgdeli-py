"""Stage 11 -- ``Get_P_Morphology``.

The gate (PORTING-PLAN.md:373) is *"PMorph matches exactly; Peaks to 1e-9"*. There was no
MATLAB golden for those outputs -- ``Get_P_Morphology`` is a leaf and was deferred to last --
so ``tools/matlab/gen_stage11_goldens.m`` banked them (before the trial licence expired
2026-08-03) across one record per database, 250-1000 Hz. This file replays that golden.

The function is fed MATLAB's *own* FPT cell (stored in the golden), so this isolates
``Get_P_Morphology`` from annotation parity, which is Stage 10's gate. Two tiers:

* **Tier 1** -- the bundled example. Its signal lives in the submodule, so the committed golden
  carries only the FPT/PMorph/Peaks and one lead's filtered checkpoints. The example alone
  reaches ``PMorph`` in ``{-3, -2, -1, 1, 3}``.
* **Tier 2** (``@slow``) -- the eight corpus records, spanning every native sample rate and,
  between them, the full label set ``{-3..3}`` (incartdb hits all seven).

The one fidelity toggle is **B27**: both low-pass filters hardcode ``SampleRate = 1000``. The
``matlab`` arm loads the pinned taps regardless of ``fs``; the ``fixed`` arm re-designs at the
true rate. ``test_b27_*`` is the negative control -- it proves the two arms genuinely diverge on
a non-1000 Hz record and that only the ``matlab`` arm reproduces the golden.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from scipy.io import loadmat

from ecgdeli._fidelity import fidelity
from ecgdeli._matlab.processing import get_p_morphology as GPM  # noqa: N812
from ecgdeli._matlab.processing._fir_taps import design_lowpass_fir, matlab_taps
from ecgdeli._matlab.processing.get_p_morphology import Get_P_Morphology

from .conftest import GOLDEN_DIR, GOLDEN_FULL_DIR, RTOL, _load

S11 = GOLDEN_DIR / "stage11"
S11_FULL = GOLDEN_FULL_DIR / "stage11"
FULL_RECORDS = sorted(p.stem for p in S11_FULL.glob("*.npz")) if S11_FULL.exists() else []

EXAMPLE_MAT = Path(__file__).resolve().parent.parent / "porting" / "original" / "Example"


def _fpt(g: dict[str, npt.NDArray[Any]]) -> list[npt.NDArray[np.float64]]:
    """Reconstruct the per-lead FPT cell from the flattened ``fpt__NNN`` golden keys."""
    n = sum(k.startswith("fpt__") for k in g)
    return [g[f"fpt__{i:03d}"].astype(np.float64) for i in range(n)]


def _peaks(g: dict[str, npt.NDArray[Any]]) -> list[npt.NDArray[np.float64]]:
    n = sum(k.startswith("peaks__") for k in g)
    return [g[f"peaks__{i:03d}"].astype(np.float64) for i in range(n)]


def _assert_morphology_matches(
    pmorph: npt.NDArray[np.float64],
    peaks: list[npt.NDArray[np.float64] | None],
    g: dict[str, npt.NDArray[Any]],
) -> None:
    want_pm = g["pmorph"].astype(np.float64)
    assert pmorph.shape == want_pm.shape, f"PMorph shape {pmorph.shape} != {want_pm.shape}"
    # Integer class labels -- exact equality, never a tolerance.
    np.testing.assert_array_equal(pmorph, want_pm)

    want_peaks = _peaks(g)
    assert len(peaks) == len(want_peaks), "lead count differs"
    for lead, want in enumerate(want_peaks):
        got_lead = peaks[lead]
        got = got_lead if got_lead is not None else np.zeros((0, 2), dtype=np.float64)
        assert got.shape == want.shape, f"Peaks lead {lead}: {got.shape} != {want.shape}"
        np.testing.assert_allclose(got, want, rtol=RTOL, atol=1e-9, equal_nan=True)


def _example() -> tuple[npt.NDArray[np.float64], float, dict[str, npt.NDArray[Any]]]:
    g = _load(S11 / "example10s.npz")
    signal = loadmat(EXAMPLE_MAT / "s0273lre_signal.mat")["signal"][:5000, :].astype(np.float64)
    return signal, float(g["fs"].ravel()[0]), g


def test_example_parity() -> None:
    """Tier-1: the bundled example, PMorph exact and Peaks to 1e-9 against the MATLAB golden."""
    signal, fs, g = _example()
    assert int(g["crashed"].ravel()[0]) == 0
    pmorph, peaks = Get_P_Morphology(signal, fs, _fpt(g))
    _assert_morphology_matches(pmorph, peaks, g)


def test_example_reaches_the_shape_branches() -> None:
    """Tripwire: the Tier-1 fixture must actually exercise the classification cascade.

    A golden that only ever produced ``1`` would pass parity while testing nothing. The example
    reaches positive/negative monophasic, negative biphasic and both M-shapes.
    """
    _, _, g = _example()
    labels = set(np.unique(g["pmorph"].astype(int)).tolist())
    assert {1, -1, -2, 3, -3} <= labels, f"example lost a branch: {sorted(labels)}"


def test_filtered_checkpoint_parity() -> None:
    """The two FIR-filtered signals (``signalLP`` @15 Hz, ``MsignalLP`` @45 Hz) match MATLAB.

    ``filtfilt`` of an FIR filter (``a = [1]``, ~470 taps) was never golden-pinned before now
    (a PARITY.md residual gap). Compare lead 1 against the re-derived MATLAB checkpoints.
    """
    signal, fs, g = _example()
    fpt = _fpt(g)
    lead = int(g["ckpt_lead"].ravel()[0]) - 1  # golden stores it 1-based
    sig_lp = GPM._prepare_lp(signal, fs, fpt, GPM._LP_BIPHASIC)
    msig_lp = GPM._prepare_lp(signal, fs, fpt, GPM._LP_MSHAPE)
    np.testing.assert_allclose(
        sig_lp[:, lead], g["signalLP_lead"].ravel(), rtol=RTOL, atol=1e-9, err_msg="signalLP"
    )
    np.testing.assert_allclose(
        msig_lp[:, lead], g["MsignalLP_lead"].ravel(), rtol=RTOL, atol=1e-9, err_msg="MsignalLP"
    )


@pytest.mark.slow
@pytest.mark.skipif(not FULL_RECORDS, reason="run `make goldens` to generate stage11_full")
@pytest.mark.parametrize("record", FULL_RECORDS)
def test_corpus_parity(record: str) -> None:
    """Tier-2: one record per database (250/257/360/500/1000 Hz), PMorph exact + Peaks 1e-9."""
    g = _load(S11_FULL / f"{record}.npz")
    if int(g["crashed"].ravel()[0]):
        pytest.skip(f"{record} crashes in MATLAB (id={g['err_id']})")
    signal = g["signal"].astype(np.float64)
    fs = float(g["fs"].ravel()[0])
    pmorph, peaks = Get_P_Morphology(signal, fs, _fpt(g))
    _assert_morphology_matches(pmorph, peaks, g)


def test_taps_are_banked_bit_for_bit() -> None:
    """The shipped taps must equal the irreplaceable MATLAB dump exactly (B27's two vectors)."""
    d = _load(GOLDEN_DIR / "compat" / "designfilt_taps.npz")
    np.testing.assert_array_equal(matlab_taps(15.0), d["taps_15"].ravel().astype(np.float64))
    np.testing.assert_array_equal(matlab_taps(45.0), d["taps_45"].ravel().astype(np.float64))


def test_fixed_designer_reproduces_the_pinned_response_at_1000hz() -> None:
    """Validate the ``fixed``-arm designer: at fs = 1000 it meets the same equiripple spec.

    Not the same taps (a different auto-estimated order), but the same magnitude response --
    ~0 dB in the pass band, well below the 60 dB stop floor.
    """
    from scipy.signal import freqz

    pinned = matlab_taps(15.0)
    designed = design_lowpass_fir(15.0, 1000.0)
    w, h_p = freqz(pinned, worN=4096, fs=1000.0)
    _, h_d = freqz(designed, worN=4096, fs=1000.0)
    pb, sb = w <= 15.0, w >= 20.0
    assert np.max(np.abs(20 * np.log10(np.abs(h_d[pb])))) < 0.5  # pass ripple within spec
    assert np.max(20 * np.log10(np.abs(h_d[sb]))) < -55.0  # stop attenuation near 60 dB
    # sanity: the pinned filter meets the same spec
    assert np.max(np.abs(20 * np.log10(np.abs(h_p[pb])))) < 0.5


def test_b27_matlab_arm_ignores_samplerate_fixed_arm_does_not() -> None:
    """B27 negative control, on a 500 Hz record.

    ``matlab`` mode loads the 1000 Hz taps whatever ``fs`` is -- so its filtered signal is what
    the golden banked. ``fixed`` mode re-designs at 500 Hz, giving a *different* filter and a
    measurably different filtered signal. This proves (a) the bug is real and load-bearing and
    (b) only the ``matlab`` arm reproduces the golden.
    """
    record = "ptbxl__00001_hr"
    if record not in FULL_RECORDS:
        pytest.skip("run `make goldens` to generate stage11_full")
    g = _load(S11_FULL / f"{record}.npz")
    signal = g["signal"].astype(np.float64)
    fs = float(g["fs"].ravel()[0])
    assert fs != 1000.0, "this control needs a non-1000 Hz record"
    fpt = _fpt(g)
    lead = int(g["ckpt_lead"].ravel()[0]) - 1

    with fidelity("matlab"):
        assert np.array_equal(GPM._lowpass_taps(15.0, fs), matlab_taps(15.0))
        lp_matlab = GPM._prepare_lp(signal, fs, fpt, GPM._LP_BIPHASIC)
    np.testing.assert_allclose(lp_matlab[:, lead], g["signalLP_lead"].ravel(), rtol=RTOL, atol=1e-9)

    with fidelity("fixed"):
        fixed_taps = GPM._lowpass_taps(15.0, fs)
        lp_fixed = GPM._prepare_lp(signal, fs, fpt, GPM._LP_BIPHASIC)
    assert fixed_taps.size != matlab_taps(15.0).size or not np.array_equal(
        fixed_taps, matlab_taps(15.0)
    ), "fixed arm must re-design, not reuse the 1000 Hz taps"
    # The re-designed filter changes the signal well above the parity tolerance.
    assert np.max(np.abs(lp_fixed[:, lead] - g["signalLP_lead"].ravel())) > 1e-6
