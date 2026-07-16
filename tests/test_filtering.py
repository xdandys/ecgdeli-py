"""Stage 2 -- ``Filtering/``, against MATLAB R2026a goldens.

Every test here is a claim about MATLAB, and every claim is pinned by a golden dumped from
the real toolbox. Three of them are **tripwires**: they assert that the obvious, wrong
implementation *fails*. Without those, the fixes they guard look like arbitrary style
choices and the next person tidies them away:

* :func:`test_scipy_default_sos_pairing_would_be_wrong` -- E9
* :func:`test_centres_first_histogram_would_be_wrong` -- the ``mhist`` edge construction
* :func:`test_smooth_highpass_is_butterworth` -- B29

Tolerances are the project defaults (``RTOL``/``ATOL``, DESIGN.md fidelity policy). Stage 2 needs no
deviation: the worst residual anywhere in the stage is 7.0e-13, on the Butterworth cascade.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import scipy.signal

from ecgdeli import compat
from ecgdeli._matlab.filtering import (
    ECG_Baseline_Removal,
    ECG_High_Filter,
    ECG_High_Low_Filter,
    ECG_Low_Filter,
    Isoline_Correction,
    Notch_Filter,
)
from ecgdeli._matlab.filtering._shared import butter_sos

from .conftest import ATOL, GOLDEN_FULL_DIR, RTOL, assert_close

FS = (250, 257, 360, 500, 1000)
BRANCHES = ("B", "G", "S")


def _tier2(fs: int) -> dict[str, np.typing.NDArray[np.float64]]:
    """The 12-lead Tier-2 golden, or a skip. It is gitignored, so a clone will not have it."""
    path = GOLDEN_FULL_DIR / "filtering" / f"filtering_{fs}hz.npz"
    if not path.exists():
        pytest.skip(f"Tier-2 golden {path.name} not generated; run `make goldens`")
    with np.load(path, allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


def _close(actual: npt.ArrayLike, expected: npt.ArrayLike, *, what: str = "signal") -> None:
    """:func:`assert_close`, but flattened first.

    The port returns MATLAB's shapes -- a single channel comes back ``(N, 1)``, not ``(N,)``
    -- while ``savemat``/``np.load`` hand some goldens back as ``(N,)``. Comparing the two
    directly does not fail loudly; NumPy *broadcasts* them into an N x N matrix and then
    reports a mismatch, which reads exactly like a numerical error and is not one. Ravel
    both and the comparison means what it looks like it means.
    """
    assert_close(
        np.asarray(actual, dtype=np.float64).ravel(),
        np.asarray(expected, dtype=np.float64).ravel(),
        what=what,
    )


# --------------------------------------------------------------------------------------
# Tier 1 -- committed, single-lead, runs in CI
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("fs", FS)
def test_the_golden_is_self_consistent(golden, fs: int) -> None:  # type: ignore[no-untyped-def]
    """``y_golden == f(x_golden)``. The first version of these goldens did not satisfy this.

    ``gen_filter_goldens.m`` used to filter the full 10 s x 12-lead signal and only then cut
    lead 1 / 5 s out of the input *and* the output. That is valid only for a pointwise
    operation, and none of these six are: ``Isoline_Correction`` subtracts the mode of a
    histogram taken over the whole signal. So the committed goldens shipped ``x_5s`` next to
    ``f(x_full)``, and a **correct** port failed them by about one bin width.

    This test is the reason that cannot come back. It is deliberately the cheapest possible
    check -- recompute one output and compare -- because its value is entirely in existing.
    """
    g = golden(f"filtering/filtering_{fs}hz")
    x = g["x"].ravel().astype(float)
    iso = Isoline_Correction(x)[0]
    _close(iso, g["iso"].ravel(), what=f"iso@{fs}Hz is not f(x) of the shipped x")


@pytest.mark.parametrize("fs", FS)
def test_isoline_correction(golden, fs: int) -> None:  # type: ignore[no-untyped-def]
    """Offset is the modal bin's **centre**, and the histogram is MATLAB's, not NumPy's."""
    g = golden(f"filtering/filtering_{fs}hz")
    x = g["x"].ravel().astype(float)

    iso, offset, frequency, bins = Isoline_Correction(x)
    _close(iso, g["iso"].ravel(), what=f"iso@{fs}Hz")
    _close(offset, g["iso_offset"].ravel(), what=f"iso_offset@{fs}Hz")
    _close(bins, g["iso_bins"].ravel(), what=f"iso_bins@{fs}Hz")
    # Counts are integers: exact, not close.
    np.testing.assert_array_equal(
        frequency.ravel(), g["iso_freq"].ravel(), err_msg=f"iso_freq@{fs}Hz"
    )

    iso512, offset512, _, _ = Isoline_Correction(x, 512)
    _close(iso512, g["iso512"].ravel(), what=f"iso512@{fs}Hz")
    _close(offset512, g["iso512_offset"].ravel(), what=f"iso512_offset@{fs}Hz")


@pytest.mark.parametrize("fs", FS)
@pytest.mark.parametrize("branch", BRANCHES)
def test_the_three_filters(golden, fs: int, branch: str) -> None:  # type: ignore[no-untyped-def]
    """HP, LP and their composition, on both cutoff pairs ECGdeli actually uses."""
    g = golden(f"filtering/filtering_{fs}hz")
    x = g["x"].ravel().astype(float)

    _close(ECG_High_Filter(x, fs, 0.5, branch), g[f"hp_{branch}"].ravel(), what=f"hp_{branch}@{fs}")
    _close(ECG_Low_Filter(x, fs, 30, branch), g[f"lp_{branch}"].ravel(), what=f"lp_{branch}@{fs}")
    _close(
        ECG_High_Low_Filter(x, fs, 0.5, 30, branch),
        g[f"hplp_{branch}"].ravel(),
        what=f"hplp_{branch}@{fs}",
    )
    _close(
        ECG_High_Low_Filter(x, fs, 1, 40, branch),
        g[f"demo_{branch}"].ravel(),
        what=f"demo_{branch}@{fs}",
    )


@pytest.mark.parametrize("fs", FS)
def test_baseline_removal(golden, fs: int) -> None:  # type: ignore[no-untyped-def]
    """Both outputs, both overlap settings, plus the degenerate ``overlap == 1`` branch."""
    g = golden(f"filtering/filtering_{fs}hz")
    x = g["x"].ravel().astype(float)

    filt, baseline = ECG_Baseline_Removal(x, fs, 1, 0.5)
    _close(filt, g["baseline_filt"].ravel(), what=f"baseline_filt@{fs}")
    _close(baseline, g["baseline"].ravel(), what=f"baseline@{fs}")

    filt_t, baseline_t = ECG_Baseline_Removal(x, fs, 0.75, 0.75)
    _close(filt_t, g["baseline_filt_t"].ravel(), what=f"baseline_filt_t@{fs}")
    _close(baseline_t, g["baseline_t"].ravel(), what=f"baseline_t@{fs}")

    filt_1, baseline_1 = ECG_Baseline_Removal(x, fs, 1, 1)
    _close(filt_1, g["baseline_filt_ov1"].ravel(), what=f"baseline_filt_ov1@{fs}")
    _close(baseline_1, g["baseline_ov1"].ravel(), what=f"baseline_ov1@{fs}")


@pytest.mark.parametrize("fs", FS)
def test_baseline_removal_decomposes_the_signal(golden, fs: int) -> None:  # type: ignore[no-untyped-def]
    """``signal == filtered + baseline``, exactly.

    It holds only because the trailing isoline offset is added *back* into the baseline
    rather than being dropped. Drop it and the two outputs stop summing to the input --
    which no golden comparison would catch, because both would still individually match to
    within their own tolerance while the decomposition silently stopped being one.
    """
    g = golden(f"filtering/filtering_{fs}hz")
    x = g["x"].ravel().astype(float)
    filt, baseline = ECG_Baseline_Removal(x, fs, 1, 0.5)
    _close(filt.ravel() + baseline.ravel(), x, what=f"filt+baseline != x @{fs}")


@pytest.mark.parametrize("fs", FS)
def test_baseline_removal_rejects_a_bad_overlap(fs: int) -> None:
    """``ECG_Baseline_Removal.m:72``: MATLAB errors outside [0, 1]. So do we."""
    x = np.zeros(4 * fs)
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="overlap"):
            ECG_Baseline_Removal(x, fs, 1, bad)


@pytest.mark.parametrize("fs", FS)
def test_notch_filter(golden, fs: int) -> None:  # type: ignore[no-untyped-def]
    """FFT-domain mains rejection, at both mains frequencies."""
    g = golden(f"filtering/filtering_{fs}hz")
    x = g["x"].ravel().astype(float)
    _close(Notch_Filter(x, fs, 50, 1), g["notch50"].ravel(), what=f"notch50@{fs}")
    _close(Notch_Filter(x, fs, 60, 1), g["notch60"].ravel(), what=f"notch60@{fs}")


@pytest.mark.parametrize("fs", FS)
def test_the_demo_chain(golden, fs: int) -> None:  # type: ignore[no-untyped-def]
    """HP/LP(1,40) -> Notch(50) -> Isoline. This is what every later stage consumes."""
    g = golden(f"filtering/filtering_{fs}hz")
    x = g["x"].ravel().astype(float)
    chain = Notch_Filter(ECG_High_Low_Filter(x, fs, 1, 40), fs, 50, 1)
    iso, offset, _, _ = Isoline_Correction(chain)
    _close(iso, g["chain_iso"].ravel(), what=f"chain_iso@{fs}")
    _close(offset, g["chain_offset"].ravel(), what=f"chain_offset@{fs}")


# --------------------------------------------------------------------------------------
# The edge branches -- each is live MATLAB, and none is reachable from the demo chain
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("fs", FS)
def test_isoline_correction_on_a_dead_lead(golden, fs: int) -> None:  # type: ignore[no-untyped-def]
    """A flat channel has ``max == min``, so the bin width would be zero.

    ``hist.m`` widens the range instead, which lands the constant on a bin *centre* -- so
    the mode is the constant, the offset is the constant, and the lead comes out exactly
    zeroed. NumPy would hand you a degenerate histogram and, downstream, NaN.
    """
    g = golden(f"filtering/filtering_{fs}hz")
    n = g["x"].size

    iso, offset, _, _ = Isoline_Correction(np.zeros(n))
    _close(iso, g["iso_flat"].ravel(), what=f"iso_flat@{fs}")
    _close(offset, g["iso_flat_offset"].ravel(), what=f"iso_flat_offset@{fs}")

    iso_c, offset_c, _, _ = Isoline_Correction(np.full(n, 0.75))
    _close(iso_c, g["iso_const"].ravel(), what=f"iso_const@{fs}")
    _close(offset_c, g["iso_const_offset"].ravel(), what=f"iso_const_offset@{fs}")
    _close(iso_c, np.zeros(n), what="a constant lead must correct to exactly zero")


@pytest.mark.parametrize("fs", FS)
def test_a_lying_vector_comes_back_lying(golden, fs: int) -> None:  # type: ignore[no-untyped-def]
    """``ECG_High_Filter.m:53-62``: a row vector is stood up, filtered, and laid back down.

    Only the two vector filters do this. ``Isoline_Correction``, ``Notch_Filter`` and
    ``ECG_Baseline_Removal`` do **not**, so a row vector reaching those is read as many
    one-sample channels -- MATLAB's behaviour, and a trap for anyone who assumes the
    orientation handling is uniform across the package.
    """
    g = golden(f"filtering/filtering_{fs}hz")
    row = g["x"].ravel().astype(float)[None, :]

    hp = ECG_High_Filter(row, fs, 0.5)
    assert hp.shape == row.shape, "a lying vector must come back lying"
    _close(hp.ravel(), g["hp_rowvec"].ravel(), what=f"hp_rowvec@{fs}")

    lp = ECG_Low_Filter(row, fs, 30)
    assert lp.shape == row.shape
    _close(lp.ravel(), g["lp_rowvec"].ravel(), what=f"lp_rowvec@{fs}")


@pytest.mark.parametrize("fs", FS)
def test_a_cutoff_above_nyquist_is_clamped(golden, fs: int) -> None:  # type: ignore[no-untyped-def]
    """``ECG_High_Filter.m:98-101``: warn, then clamp to ``floor(fs/2 - 1)``. Not an error."""
    g = golden(f"filtering/filtering_{fs}hz")
    x = g["x"].ravel().astype(float)
    _close(ECG_High_Filter(x, fs, fs), g["hp_nyquist"].ravel(), what=f"hp_nyquist@{fs}")
    _close(ECG_Low_Filter(x, fs, fs), g["lp_nyquist"].ravel(), what=f"lp_nyquist@{fs}")


def test_an_unknown_filter_type_is_an_error() -> None:
    """``ECG_High_Filter.m:76``: MATLAB errors. Silently defaulting to Butterworth would be
    the friendly thing to do, and would hide a typo in a caller's filter selection."""
    x = np.zeros(2000)
    with pytest.raises(ValueError, match="Filter type not recognized"):
        ECG_High_Filter(x, 500, 0.5, "Chebyshev")
    with pytest.raises(ValueError, match="Filter type not recognized"):
        ECG_Low_Filter(x, 500, 30, "Chebyshev")


# --------------------------------------------------------------------------------------
# The three tripwires -- each asserts that the WRONG implementation fails
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("fs", FS)
def test_sos_matches_matlab_zp2sos(golden, fs: int) -> None:  # type: ignore[no-untyped-def]
    """The filter *design* itself, pinned. (Erratum E9.)

    Comparing only filtered outputs would tell us something is wrong without saying what.
    These four coefficient matrices split "wrong filter design" from "wrong filtfilt", which
    is the difference between a five-minute fix and a lost afternoon.
    """
    g = golden(f"filtering/filtering_{fs}hz")
    for key, fc, btype in (
        ("sos_hp_qrs", 0.5, "high"),
        ("sos_lp_qrs", 30, "low"),
        ("sos_hp_demo", 1, "high"),
        ("sos_lp_demo", 40, "low"),
    ):
        _close(butter_sos(3, fc, fs, btype), g[key], what=f"{key}@{fs}Hz")


def _centres_first_counts(x: npt.NDArray[np.float64], n: int) -> npt.NDArray[np.intp]:
    """``mhist`` as Stage 1 shipped it: centres first, edges recovered from them."""
    lo, hi = float(x.min()), float(x.max())
    width = (hi - lo) / n
    centers = lo + width * (np.arange(n) + 0.5)
    edges = centers[:-1] + width / 2.0
    counts: npt.NDArray[np.intp] = np.bincount(np.searchsorted(edges, x, side="left"), minlength=n)
    return counts


@pytest.mark.parametrize("fs", FS)
def test_scipy_default_sos_pairing_would_be_wrong(golden, fs: int) -> None:  # type: ignore[no-untyped-def]
    """TRIPWIRE (E9). SciPy's default ``zpk2sos`` pairing does not reproduce MATLAB's.

    For a 3rd-order Butterworth **low**-pass, MATLAB gives the real-pole section one zero;
    SciPy's ``pairing='nearest'`` gives it two. Same transfer function, different split.

    Note carefully what this test does and does not assert. It pins the **coefficients**,
    because that is where the disagreement lives. It does *not* claim the filters in this
    package come out wrong under the naive pairing -- they do not, and asserting that they
    would is the mistake this test exists to prevent someone from re-making.

    The split changes ``filtfilt``'s per-section ``padlen`` from 3 to 6, and therefore
    changes the edge transients, and *only* the edge transients. Every filter here first
    replicates each edge for ten seconds, so the transient forms in flat padding and the two
    pairings converge to ~1e-15. Applied to a **bare** signal, the same two matrices differ
    by up to 1.1e-01 -- which is what :func:`test_unpadded_filtfilt_is_where_e9_bites` shows.

    So E9 is latent in Stage 2 and lethal one call site away. ``keep_odd`` is used because it
    is correct, not because anything here can feel it.
    """
    g = golden(f"filtering/filtering_{fs}hz")
    z, p, k = scipy.signal.butter(3, 2 * 30 / fs, btype="low", output="zpk")
    naive = np.asarray(scipy.signal.zpk2sos(z, p, k))  # pairing='nearest', the default

    assert not np.allclose(naive, g["sos_lp_qrs"], rtol=RTOL, atol=ATOL), (
        "scipy's default zpk2sos pairing now matches MATLAB's zp2sos -- if this ever fires, "
        "E9 has been fixed upstream and _shared.zp2sos can drop pairing='keep_odd'"
    )
    # ...and the pairing we do use reproduces MATLAB exactly.
    _close(butter_sos(3, 30, fs, "low"), g["sos_lp_qrs"], what=f"keep_odd sos_lp@{fs}")

    # The high-pass agrees under BOTH pairings. This is the coincidence that hides E9.
    z, p, k = scipy.signal.butter(3, 2 * 0.5 / fs, btype="high", output="zpk")
    _close(np.asarray(scipy.signal.zpk2sos(z, p, k)), g["sos_hp_qrs"], what=f"hp sos@{fs}")


@pytest.mark.parametrize("fs", FS)
def test_unpadded_filtfilt_is_where_e9_bites(golden, fs: int) -> None:  # type: ignore[no-untyped-def]
    """E9's blast radius, measured rather than assumed.

    The two pairings give ``filtfilt`` a different per-section ``padlen`` (3 vs 6), which
    changes the edge transient and nothing else. So the damage is a property of the signal's
    *edges*, and splits cleanly in two:

    * on a **bare** signal -- 7.8e-05 to 3.6e-03 across these five rates on this record, and
      as much as 1.1e-01 on the longer ``compat/mfiltfilt`` fixture. Signal-dependent, but
      never less than four orders above the 1e-9 gate.
    * inside ``ECG_Low_Filter`` -- **~1e-15**. Ten seconds of edge replication means the
      transient forms in flat padding, and the two pairings converge completely.

    Both halves matter. The first is why ``keep_odd`` is not optional. The second is why no
    Stage-2 golden could ever have caught it -- and why the next stage to hand ``filtfilt``
    an unpadded signal needs to know this before it does.
    """
    g = golden(f"filtering/filtering_{fs}hz")
    x = g["x"].ravel().astype(float)

    z, p, k = scipy.signal.butter(3, 2 * 30 / fs, btype="low", output="zpk")
    naive = np.asarray(scipy.signal.zpk2sos(z, p, k))
    matlab = np.asarray(g["sos_lp_qrs"], dtype=float)

    bare_gap = np.max(np.abs(compat.mfiltfilt_sos(naive, x) - compat.mfiltfilt_sos(matlab, x)))
    assert bare_gap > 1e-5, (
        f"unpadded filtfilt should diverge under the two pairings; got {bare_gap:.2e}"
    )

    pad = int(compat.mround(fs * 10))
    padded = compat.wextend_sp0(x, pad, "b")
    a = compat.mfiltfilt_sos(naive, padded)[pad : padded.size - pad]
    b = compat.mfiltfilt_sos(matlab, padded)[pad : padded.size - pad]
    assert np.max(np.abs(a - b)) < 1e-12, (
        "ECGdeli's 10 s edge extension should absorb the padlen difference entirely"
    )


def test_centres_first_histogram_would_be_wrong() -> None:
    """TRIPWIRE. ``mhist`` must build the **edges** first, as ``hist.m`` does.

    Deriving the edges from the centres is algebraically identical and differs by an ULP.
    That only matters on *quantised* data, where samples sit exactly on edges -- so this is
    a quantisation bug, not a sample-rate bug, and it lands on real records at every rate.

    It is asserted here on the committed **snippets** rather than on the filtering goldens,
    for a reason worth stating: four of the five filtering goldens were *resampled* in
    MATLAB, and resampling smooths the quanta away. Those goldens cannot see this bug. Real
    records can, and do -- which is precisely how Stage 1 shipped it with a green suite.
    """
    snippets = sorted((Path(__file__).resolve().parent / "goldens" / "snippets").glob("*.npz"))
    if not snippets:
        pytest.skip("snippets not generated; run `make snippets`")

    diverged = 0
    for path in snippets:
        with np.load(path, allow_pickle=False) as npz:
            sig = np.atleast_2d(npz["signal"].astype(float))
        if sig.shape[0] == 1:
            sig = sig.T
        for lead in range(sig.shape[1]):
            v = np.ascontiguousarray(sig[:, lead])
            n = min(2**10, v.size)
            counts, _ = compat.mhist(v, n)
            if not np.array_equal(counts, _centres_first_counts(v, n)):
                diverged += 1

    assert diverged > 0, (
        "the centres-first construction should misbin at least one real quantised lead; "
        "if this ever stops being true the snippets have lost their ADC quantisation and "
        "this tripwire is no longer guarding anything"
    )


@pytest.mark.slow
def test_the_centres_first_histogram_moves_the_isoline_offset() -> None:
    """The harm, not just the divergence: a misbinned mode is a DC error on a whole lead.

    On the bundled 12-lead record at 1000 Hz, lead 10, 512 bins, the centres-first
    construction moves the mode one bin, so ``Isoline_Correction`` subtracts 0.601 where
    MATLAB subtracts 0.598. Three millivolts of DC, on every sample of that lead, with no
    NaN and no warning -- which is why "it's only an ULP" is the wrong way to think about it.
    """
    g = _tier2(1000)
    lead10 = np.ascontiguousarray(g["x"].astype(float)[:, 9])

    counts, centers = compat.mhist(lead10, 512)
    correct = centers[int(np.argmax(counts))]
    naive = centers[int(np.argmax(_centres_first_counts(lead10, 512)))]

    _close(correct, g["iso512_offset"].ravel()[9], what="lead 10 iso512 offset")
    assert abs(correct - naive) > 1e-3, "expected the mode to move a whole bin, not an ULP"


@pytest.mark.parametrize("fs", FS)
def test_smooth_highpass_is_butterworth(golden, fs: int) -> None:  # type: ignore[no-untyped-def]
    """TRIPWIRE (B29). ECGdeli has no smooth high-pass.

    ``ECG_High_Filter.m:105`` guards the Butterworth branch with
    ``if case_var==1 || case_var==3`` -- case 1 being *Smooth*. So the dispatch accepts the
    word 'Smooth' and then ignores it. Its sibling ``ECG_Low_Filter`` has a real three-way
    switch, which is what makes this look like an omission rather than a design.

    Replicated, not repaired: there is no ground truth for what a smooth high-pass *should*
    be, so inventing one would put the stage's only untestable branch in its hottest path.
    """
    g = golden(f"filtering/filtering_{fs}hz")
    np.testing.assert_array_equal(
        g["hp_S"].ravel(),
        g["hp_B"].ravel(),
        err_msg="MATLAB itself must show S == B for the high-pass",
    )
    _close(ECG_High_Filter(g["x"].ravel().astype(float), fs, 0.5, "S"), g["hp_B"].ravel())

    # ...while the LOW-pass smooth branch is genuinely its own filter.
    assert not np.allclose(g["lp_S"].ravel(), g["lp_B"].ravel(), rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------------------
# Tier 2 -- 12 leads. Gitignored, so `slow`. This is where the column loop is gated.
# --------------------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("fs", FS)
@pytest.mark.parametrize("branch", BRANCHES)
def test_all_twelve_leads(fs: int, branch: str) -> None:
    """The real gate. Tier 1 is single-lead and cannot see a column-loop bug.

    ``Isoline_Correction`` returns a **per-lead** offset vector, and every filter loops over
    columns. A broadcast that silently applied lead 1's offset to all twelve would pass
    every Tier-1 test in this file.
    """
    g = _tier2(fs)
    x = g["x"].astype(float)
    assert x.shape[1] == 12

    _close(ECG_High_Filter(x, fs, 0.5, branch), g[f"hp_{branch}"], what=f"hp@{fs}")
    _close(ECG_Low_Filter(x, fs, 30, branch), g[f"lp_{branch}"], what=f"lp@{fs}")
    _close(ECG_High_Low_Filter(x, fs, 1, 40, branch), g[f"demo_{branch}"], what=f"demo@{fs}")


@pytest.mark.slow
@pytest.mark.parametrize("fs", FS)
def test_the_per_lead_offset_vector(fs: int) -> None:
    """Twelve leads, twelve independently-computed offsets."""
    g = _tier2(fs)
    x = g["x"].astype(float)

    iso, offset, frequency, bins = Isoline_Correction(x)
    assert offset.shape == (12,)
    _close(iso, g["iso"], what=f"iso 12-lead@{fs}")
    _close(offset, g["iso_offset"].ravel(), what=f"iso_offset 12-lead@{fs}")
    _close(bins, g["iso_bins"], what=f"iso_bins@{fs}")
    np.testing.assert_array_equal(frequency, g["iso_freq"], err_msg=f"iso_freq 12-lead@{fs}")

    filt, baseline = ECG_Baseline_Removal(x, fs, 1, 0.5)
    _close(filt, g["baseline_filt"], what=f"baseline_filt 12-lead@{fs}")
    _close(baseline, g["baseline"], what=f"baseline 12-lead@{fs}")
    _close(Notch_Filter(x, fs, 50, 1), g["notch50"], what=f"notch50 12-lead@{fs}")


@pytest.mark.slow
@pytest.mark.parametrize("fs", FS)
def test_the_demo_chain_on_twelve_leads(fs: int) -> None:
    """The exact cascade ``Annotate_ExampleECG.m`` runs, which Stage 4 onward depends on."""
    g = _tier2(fs)
    x = g["x"].astype(float)
    chain = Notch_Filter(ECG_High_Low_Filter(x, fs, 1, 40), fs, 50, 1)
    iso, offset, _, _ = Isoline_Correction(chain)
    _close(iso, g["chain_iso"], what=f"chain_iso 12-lead@{fs}")
    _close(offset, g["chain_offset"].ravel(), what=f"chain_offset 12-lead@{fs}")


def test_the_tier2_goldens_exist_locally() -> None:
    """A signpost, not a gate. Tier 2 is where the confidence lives (PORTING-PLAN §6.3)."""
    missing = [
        fs for fs in FS if not (GOLDEN_FULL_DIR / "filtering" / f"filtering_{fs}hz.npz").exists()
    ]
    if missing:
        pytest.skip(f"Tier-2 filtering goldens absent for fs={missing}; run `make goldens`")
    assert not missing


def test_the_matlab_source_is_where_we_say_it_is() -> None:
    """The six ports must stay diffable against the submodule they were transliterated from."""
    src = Path(__file__).resolve().parent.parent / "porting" / "original" / "Filtering"
    if not src.exists():
        pytest.skip("MATLAB submodule not checked out")
    for name in (
        "Isoline_Correction",
        "ECG_High_Filter",
        "ECG_Low_Filter",
        "ECG_High_Low_Filter",
        "ECG_Baseline_Removal",
        "Notch_Filter",
    ):
        assert (src / f"{name}.m").exists(), f"{name}.m vanished from the submodule"
