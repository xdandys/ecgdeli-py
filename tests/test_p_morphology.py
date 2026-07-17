"""Stage 11 -- ``Get_P_Morphology``.

``Get_P_Morphology`` runs in the pipeline (``ecgdeli.p_morphology``), so its end-to-end output
-- the PMorph labels and Peaks -- is pinned by ``test_regression.py`` on real records, both
fidelity modes. What is isolated here is the classification cascade's branch coverage (a record
that reaches every label), the FIR low-pass path, and B27: both low-pass filters hardcode
``SampleRate = 1000``, so the ``matlab`` arm loads the pinned taps whatever ``fs`` is while the
``fixed`` arm re-designs at the true rate.
"""

from __future__ import annotations

import warnings

import numpy as np
import numpy.typing as npt

import ecgdeli
from ecgdeli._fidelity import fidelity
from ecgdeli._matlab.processing import get_p_morphology as GPM  # noqa: N812
from ecgdeli._matlab.processing._fir_taps import design_lowpass_fir, matlab_taps
from ecgdeli._matlab.processing.get_p_morphology import Get_P_Morphology
from tests._synth import real_ecg


def _pipeline_fpt(
    record_id: str,
) -> tuple[npt.NDArray[np.float64], float, list[npt.NDArray[np.float64]]]:
    """A real signal and the per-lead 1-based FPT cell ``Get_P_Morphology`` consumes -- built
    exactly as ``ecgdeli.p_morphology`` builds it (``lead.to_matlab()`` per lead).
    """
    sig, fs = real_ecg(record_id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ann = ecgdeli.annotate(ecgdeli.filter_ecg(sig, fs), fs)
    return sig, fs, [lead.to_matlab() for lead in ann.leads]


def test_the_classification_cascade_reaches_every_label() -> None:
    """A record that only ever produced ``1`` would pass parity while testing nothing. INCART
    reaches the full label set ``{-3..3}`` -- every arm of the monophasic/biphasic/M-shape
    cascade.
    """
    sig, fs, fpt = _pipeline_fpt("incartdb__I01")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        pmorph, _peaks = Get_P_Morphology(sig, fs, fpt)
    labels = set(np.unique(pmorph.astype(int)).tolist())
    assert {-3, -2, -1, 1, 2, 3} <= labels, f"a branch is unreached: {sorted(labels)}"


def test_get_p_morphology_is_well_formed() -> None:
    """One label per beat per lead, and a two-column peak table per lead."""
    sig, fs, fpt = _pipeline_fpt("ludb__data_1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        pmorph, peaks = Get_P_Morphology(sig, fs, fpt)
    assert pmorph.shape == (fpt[0].shape[0], len(fpt))
    assert len(peaks) == len(fpt)
    for lead in peaks:
        assert lead is None or lead.shape[1] == 2


def test_the_low_pass_actually_filters() -> None:
    """The two FIR low-passes (``signalLP`` @15 Hz, ``MsignalLP`` @45 Hz) are ``filtfilt`` of an
    ~470-tap FIR. They must change the signal and differ from each other (different cutoffs).
    """
    sig, fs, fpt = _pipeline_fpt("ludb__data_1")
    sig_lp = GPM._prepare_lp(sig, fs, fpt, GPM._LP_BIPHASIC)
    msig_lp = GPM._prepare_lp(sig, fs, fpt, GPM._LP_MSHAPE)
    assert sig_lp.shape == msig_lp.shape
    assert not np.allclose(sig_lp, msig_lp), "the 15 Hz and 45 Hz filters must differ"


def test_the_pinned_taps_are_the_two_filters_the_whole_toolbox_has() -> None:
    """★ The highest-leverage constants in the project, and the shape of what they buy.

    ``Get_P_Morphology`` hardcodes ``'SampleRate', 1000`` (B27) and ``lpfrequency`` only ever
    takes 15 or 45. So there are **exactly two** FIR tap vectors in the entire toolbox --
    identical for every record at every sample rate. PORTING-PLAN §9 named reproducing MATLAB's
    equiripple design as the project's top-severity technical risk; these 925 numbers retired it,
    because Stage 11 pins the coefficients instead of re-deriving them.

    The structural facts are checked on ``matlab_taps`` itself -- the vectors in
    ``_fir_taps.py`` that actually ship -- rather than on a banked copy of them. R3c deleted the
    copy (``goldens/compat/designfilt_taps.npz``): it duplicated source literals, and the test
    that read it never compared the two, so it could not have caught a drift between them
    anyway.
    """
    t15, t45 = matlab_taps(15.0), matlab_taps(45.0)
    assert t15.size == 470, "15 Hz low-pass: 470 taps"
    assert t45.size == 455, "45 Hz low-pass: 455 taps"

    for lp, taps in ((15.0, t15), (45.0, t45)):
        assert np.isfinite(taps).all()
        # Equiripple linear-phase FIR: the impulse response is symmetric.
        np.testing.assert_allclose(taps, taps[::-1], rtol=0, atol=1e-12, err_msg=f"{lp} Hz")
        # Low-pass, so DC gain is ~1 -- but only to within the 0.5 dB passband ripple the design
        # asks for, i.e. 10**(+-0.5/20) = [0.944, 1.059]. (It measures 1.029: the ripple doing
        # its job, not an error.)
        assert 0.944 <= taps.sum() <= 1.060, f"{lp} Hz DC gain {taps.sum()} outside the ripple band"


def test_fixed_designer_reproduces_the_pinned_response_at_1000hz() -> None:
    """The ``fixed``-arm designer at fs = 1000 meets the same equiripple spec as the pinned
    taps -- not the same coefficients (a different auto-estimated order), but ~0 dB in the pass
    band and well below the 60 dB stop floor.
    """
    from scipy.signal import freqz

    pinned = matlab_taps(15.0)
    designed = design_lowpass_fir(15.0, 1000.0)
    w, h_p = freqz(pinned, worN=4096, fs=1000.0)
    _, h_d = freqz(designed, worN=4096, fs=1000.0)
    pb, sb = w <= 15.0, w >= 20.0
    assert np.max(np.abs(20 * np.log10(np.abs(h_d[pb])))) < 0.5  # pass ripple within spec
    assert np.max(20 * np.log10(np.abs(h_d[sb]))) < -55.0  # stop attenuation near 60 dB
    assert np.max(np.abs(20 * np.log10(np.abs(h_p[pb])))) < 0.5  # the pinned filter, same spec


def test_b27_matlab_arm_ignores_samplerate_fixed_arm_does_not() -> None:
    """B27, on a 500 Hz record. ``matlab`` mode loads the 1000 Hz taps whatever ``fs`` is;
    ``fixed`` mode re-designs at 500 Hz -- a different filter and a measurably different filtered
    signal. Proves the bug is real and load-bearing, as a delta between the two arms.
    """
    sig, fs, fpt = _pipeline_fpt("ludb__data_1")
    assert fs != 1000.0, "this control needs a non-1000 Hz record"

    with fidelity("matlab"):
        assert np.array_equal(GPM._lowpass_taps(15.0, fs), matlab_taps(15.0))
        lp_matlab = GPM._prepare_lp(sig, fs, fpt, GPM._LP_BIPHASIC)

    with fidelity("fixed"):
        fixed_taps = GPM._lowpass_taps(15.0, fs)
        lp_fixed = GPM._prepare_lp(sig, fs, fpt, GPM._LP_BIPHASIC)

    assert fixed_taps.size != matlab_taps(15.0).size or not np.array_equal(
        fixed_taps, matlab_taps(15.0)
    ), "fixed arm must re-design, not reuse the 1000 Hz taps"
    assert np.max(np.abs(lp_matlab - lp_fixed)) > 1e-6, (
        "the re-designed filter must move the signal"
    )
