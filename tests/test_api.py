"""Stage 12 -- the public :mod:`ecgdeli.api` facade.

These are not parity goldens (the parity of the underlying core is Stages 2/10/11's job). They
prove the *facade* keeps its promises: it forwards to the core faithfully, introduces **no**
coordinate shift, restores shapes, and enforces the orientation contract. The load-bearing one is
``test_annotate_introduces_no_shift`` -- a targeted D4 tripwire for the new bridging layer.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from scipy.io import loadmat

import ecgdeli
from ecgdeli import FPT, Annotation, PMorphology, Wave
from ecgdeli._matlab.filtering import ECG_High_Low_Filter, Isoline_Correction, Notch_Filter
from ecgdeli._matlab.processing import Annotate_ECG_Multi, Get_P_Morphology

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_MAT = REPO_ROOT / "porting" / "original" / "Example" / "s0273lre_signal.mat"
FS = 1000.0


@pytest.fixture(scope="module")
def raw() -> npt.NDArray[np.float64]:
    """The first 5 s of the bundled 12-lead example (fast, and every lead sees every beat)."""
    return np.asarray(loadmat(EXAMPLE_MAT)["signal"][:5000, :], dtype=np.float64)


@pytest.fixture(scope="module")
def filtered(raw: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return ecgdeli.filter_ecg(raw, FS)


@pytest.fixture(scope="module")
def annotation(filtered: npt.NDArray[np.float64]) -> Annotation:
    return ecgdeli.annotate(filtered, FS)


# --------------------------------------------------------------------------- filtering


def test_filter_ecg_equals_the_reference_chain(raw: npt.NDArray[np.float64]) -> None:
    """filter_ecg(raw, fs) is exactly ECG_High_Low_Filter -> Notch_Filter -> Isoline_Correction."""
    x = ECG_High_Low_Filter(raw, FS, 1.0, 40.0)
    x = Notch_Filter(x, FS, 50.0, 1.0)
    manual = Isoline_Correction(x)[0]
    np.testing.assert_array_equal(ecgdeli.filter_ecg(raw, FS), manual)


def test_filter_ecg_notch_none_skips_the_notch(raw: npt.NDArray[np.float64]) -> None:
    x = ECG_High_Low_Filter(raw, FS, 1.0, 40.0)
    manual = Isoline_Correction(x)[0]
    np.testing.assert_array_equal(ecgdeli.filter_ecg(raw, FS, notch=None), manual)


def test_filter_ecg_baseline_prepends_removal(raw: npt.NDArray[np.float64]) -> None:
    """baseline=True must change the result and match a manual baseline-first chain."""
    from ecgdeli._matlab.filtering import ECG_Baseline_Removal

    x, _ = ECG_Baseline_Removal(raw, FS, 1.0, 0.5)
    x = ECG_High_Low_Filter(x, FS, 1.0, 40.0)
    x = Notch_Filter(x, FS, 50.0, 1.0)
    manual = Isoline_Correction(x)[0]
    np.testing.assert_array_equal(ecgdeli.filter_ecg(raw, FS, baseline=True), manual)
    assert not np.array_equal(ecgdeli.filter_ecg(raw, FS), manual)


def test_primitives_preserve_shape(raw: npt.NDArray[np.float64]) -> None:
    lead = raw[:, 0]
    assert ecgdeli.filter_ecg(raw, FS).shape == raw.shape
    assert ecgdeli.filter_ecg(lead, FS).shape == lead.shape  # 1-D in, 1-D out
    assert ecgdeli.bandpass_filter(lead, FS).shape == lead.shape
    assert ecgdeli.notch_filter(lead, FS).shape == lead.shape
    assert ecgdeli.remove_baseline(lead, FS).shape == lead.shape
    assert ecgdeli.correct_isoline(lead).shape == lead.shape


# --------------------------------------------------------------------------- annotate


def test_annotate_introduces_no_shift(
    filtered: npt.NDArray[np.float64], annotation: Annotation
) -> None:
    """The facade's FPTs equal FPT.from_matlab of the raw core output -- cell for cell (D4)."""
    multichannel, cell = Annotate_ECG_Multi(filtered, FS)
    assert annotation.consensus == FPT.from_matlab(multichannel)
    assert annotation.n_leads == len(cell)
    for got, table in zip(annotation.leads, cell, strict=True):
        assert got == FPT.from_matlab(table)


def test_annotation_conveniences(filtered: npt.NDArray[np.float64], annotation: Annotation) -> None:
    assert annotation.n_leads == filtered.shape[1]
    assert annotation.n_beats == len(annotation.consensus)
    assert len(annotation) == annotation.n_beats
    assert annotation.fs == FS
    got = annotation.intervals()
    want = annotation.consensus.intervals(FS)
    np.testing.assert_array_equal(got.qt, want.qt)
    assert "beats" in repr(annotation) and "leads" in repr(annotation)


def test_waves_flag_populates_only_its_columns(filtered: npt.NDArray[np.float64]) -> None:
    """waves='QRS' fills the QRS columns and leaves P and T 'not detected'."""
    ann = ecgdeli.annotate(filtered, FS, waves="QRS")
    consensus = ann.consensus
    assert consensus.valid[:, Wave.R_PEAK].all()
    assert consensus.not_detected[:, Wave.P_PEAK].all()
    assert consensus.not_detected[:, Wave.T_PEAK].all()


def test_bad_waves_flag_raises_a_clean_error(filtered: npt.NDArray[np.float64]) -> None:
    with pytest.raises(ValueError, match="waves must be one of"):
        ecgdeli.annotate(filtered, FS, waves="QT")  # type: ignore[arg-type]


def test_reference_routes_through_check_r_peaks(
    filtered: npt.NDArray[np.float64], annotation: Annotation
) -> None:
    """Passing a precomputed FPT matches the core's supplied-FPT path, wrapped."""
    ref = annotation.consensus
    ann = ecgdeli.annotate(filtered, FS, reference=ref)
    multichannel, cell = Annotate_ECG_Multi(filtered, FS, "all", ref.to_matlab())
    assert ann.consensus == FPT.from_matlab(multichannel)
    for got, table in zip(ann.leads, cell, strict=True):
        assert got == FPT.from_matlab(table)


def test_reference_must_be_an_fpt(
    filtered: npt.NDArray[np.float64], annotation: Annotation
) -> None:
    with pytest.raises(TypeError, match="reference must be an ecgdeli"):
        ecgdeli.annotate(filtered, FS, reference=annotation.consensus.to_matlab())  # type: ignore[arg-type]


# --------------------------------------------------------------------------- orientation guard


def test_orientation_guard_rejects_leads_by_samples(raw: npt.NDArray[np.float64]) -> None:
    fat = raw.T  # 12 x 5000 -- leads as rows, the classic transpose mistake
    with pytest.raises(ValueError, match="more leads than samples"):
        ecgdeli.filter_ecg(fat, FS)
    with pytest.raises(ValueError, match="more leads than samples"):
        ecgdeli.annotate(fat, FS)


def test_single_lead_1d_is_accepted(raw: npt.NDArray[np.float64]) -> None:
    ann = ecgdeli.annotate(raw[:, 0], FS)
    assert ann.n_leads == 1
    assert ann.n_beats > 0


# --------------------------------------------------------------------------- p_morphology


def test_p_morphology_matches_core(raw: npt.NDArray[np.float64], annotation: Annotation) -> None:
    morph = ecgdeli.p_morphology(raw, FS, annotation)
    assert isinstance(morph, PMorphology)
    assert morph.labels.dtype == np.int64
    assert morph.labels.shape == (annotation.n_beats, annotation.n_leads)
    assert set(np.unique(morph.labels)).issubset({-3, -2, -1, 0, 1, 2, 3})

    pmorph, _ = Get_P_Morphology(raw, FS, [lead.to_matlab() for lead in annotation.leads])
    np.testing.assert_array_equal(morph.labels, pmorph.astype(np.int64))


# --------------------------------------------------------------------------- verbosity


def test_annotate_is_quiet_by_default(
    filtered: npt.NDArray[np.float64], capsys: pytest.CaptureFixture[str]
) -> None:
    """The ported detectors' `disp` chatter is swallowed unless verbose=True."""
    ecgdeli.annotate(filtered, FS)
    assert capsys.readouterr().out == ""

    ecgdeli.annotate(filtered, FS, verbose=True)
    assert capsys.readouterr().out != ""


def test_verbose_chatter_goes_to_real_stdout(filtered: npt.NDArray[np.float64]) -> None:
    """A sanity check that _maybe_quiet redirects rather than globally silencing print."""
    import contextlib

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        ecgdeli.annotate(filtered, FS, verbose=True)
    assert "Detecting P Waves" in buffer.getvalue()
