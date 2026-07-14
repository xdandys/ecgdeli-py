"""Stage 8 -- ``P_Detection``.

The gate the PORTING-PLAN wrote for this stage is *"P on/peak/off exactly match, all 12
leads, fs in {250, 500, 1000}"*. That gate is not merely insufficient (every prior stage
found its own gate insufficient); **it is unachievable, and this is the first stage where
that is true**. See :func:`test_the_p_peak_is_numerically_undecidable_on_some_beats` and
erratum E37.

`P_Detection.m:203` sorts the wavelet extrema of an RR interval by ``|amplitude|``
descending, and the winner *becomes* the P peak. When the top two candidates' amplitudes
agree to within a few ULP -- which they do, because a symmetric feature has a symmetric
wavelet response -- the winner is decided by floating-point noise. MATLAB's own two values on
``qtdb__sel104`` lead 2 differ by **one ULP** (7e-18 on 0.024). No reimplementation can
control that: the band-pass convolution alone cannot be reproduced bit-exactly (measured --
``np.convolve``, ``scipy.signal.convolve(method='direct')``, ``fftconvolve``, ``oaconvolve``
and an ``lfilter`` formulation all land 1e-16..1e-15 from MATLAB's ``conv``, none of them
closer), so a ULP-level difference in ``sum_sig`` is inevitable.

So this gate does what an honest gate must: it demands **exactness everywhere the answer is
determined**, and it **pins the exact set of leads where it is not**. 1828 of 1849; the other
21 are enumerated below and every one of them is a measured near-tie. A gate that simply
loosened the tolerance would have hidden a real bug (B48) in the same noise.

What carries the stage:

* **Tier 2** -- all 1849 corpus lead-records, every stage replayed independently against its
  own checkpoint so a failure names the stage that broke.
* **Tier 1** -- every Group A-G fixture, including the ``take_wt_max = 0`` sweep (the entire
  ``else`` half of ``search_p``, which had **zero** ground truth before this stage), five
  crash doors, and the MATLAB scalar semantics that decide each one.
* **Gate B** (``tools/matlab/tally_stage8.py``) -- branch reachability.
* **Gate C** (``tools/matlab/sabotage_stage8.py``) -- whether this gate can *fail*.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from ecgdeli._errors import MatlabError, MatlabIndexError, MatlabValueError
from ecgdeli._matlab.processing import p_detection as P  # noqa: N812
from ecgdeli._matlab.processing.p_detection import P_Detection
from ecgdeli._matlab.processing.remove_qrst import Remove_QRST
from ecgdeli.compat import mmean_rows, msortrows

from .conftest import GOLDEN_DIR, GOLDEN_FULL_DIR

S8 = GOLDEN_DIR / "stage8"
S8_FULL = GOLDEN_FULL_DIR / "stage8"
DEEP = GOLDEN_FULL_DIR / "deep"
DEEP_RECORDS = sorted(p.name for p in DEEP.iterdir() if p.is_dir()) if DEEP.exists() else []

#: Two |amplitudes| this close are a coin-flip; see the module docstring.
TIE_RTOL = 1e-12

#: The 21 corpus lead-records on which MATLAB's P peak is decided by a 1-ULP difference, and
#: the port therefore lands on the other candidate. **Measured, and pinned exactly** -- not a
#: tolerance. If this set changes, something real changed: either a numerical regression in
#: the port, or a genuine bug. `> 0` would tell us nothing (E34's lesson, one stage on).
KNOWN_TIE_LEADS = frozenset(
    {
        "incartdb__I02/lead12",
        "incartdb__I27/lead05",
        "incartdb__I27/lead07",
        "incartdb__I27/lead08",
        "incartdb__I57/lead02",
        "incartdb__I57/lead06",
        "ludb__data_110/lead08",
        "ludb__data_110/lead10",
        "ludb__data_34/lead05",
        "ludb__data_38/lead11",
        "ludb__data_74/lead05",
        "mitdb__200/lead01",
        "ptbxl__records500_03000_03284_hr/lead03",
        "ptbxl__records500_03000_03284_hr/lead08",
        "ptbxl__records500_07000_07646_hr/lead08",
        "ptbxl__records500_08000_08375_hr/lead09",
        "ptbxl__records500_10000_10193_hr/lead12",
        "ptbxl__records500_10000_10556_hr/lead06",
        "ptbxl__records500_16000_16012_hr/lead12",
        "ptbxl__records500_20000_20732_hr/lead08",
        "qtdb__sel104/lead02",
    }
)

#: `@wavelet.Dx`/`sum_sig` ride a five-filter composition (two Gaussian convolutions, the
#: sigmoid blanking, and a bidirectional SWT), so they carry the accumulated float error the
#: module docstring is about. Documented in PARITY, as Stage 7 did for its own `atol=1e-10`.
SIG_ATOL = 1e-10


# ======================================================================================
# helpers
# ======================================================================================


def _npz(path: Path) -> dict[str, npt.NDArray[Any]]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _base() -> npt.NDArray[np.float64]:
    return _npz(S8 / "base_signal.npz")["signal"].astype(np.float64)


def _fixture(name: str) -> dict[str, npt.NDArray[Any]] | None:
    for root in (S8, S8_FULL):
        if (root / f"{name}.npz").exists():
            return _npz(root / f"{name}.npz")
    return None


def _signal_of(g: dict[str, npt.NDArray[Any]]) -> npt.NDArray[Any]:
    """Reconstruct a fixture's input. Most name the shared base signal instead of copying it."""
    if "signal" in g:
        sig = g["signal"].astype(np.float64)
    else:
        sig = _base()
        if "nsamp" in g:
            sig = sig[: int(g["nsamp"].item())]
    if "cast_single" in g and bool(g["cast_single"].item()):
        sig = sig.astype(np.float32)
    if "transposed" in g and bool(g["transposed"].item()):
        sig = sig.reshape(1, -1)
    return sig


def _run(g: dict[str, npt.NDArray[Any]], *varargin: object) -> npt.NDArray[np.float64]:
    return P_Detection(_signal_of(g), float(g["fs"].item()), g["FPT"].astype(np.float64), *varargin)


def _assert_throws_like(g: dict[str, npt.NDArray[Any]], probe: str, *varargin: object) -> None:
    """The port must throw MATLAB's identifier, at MATLAB's line, or not throw at all."""
    threw = bool(g[f"{probe}__threw"].item())
    if not threw:
        _run(g, *varargin)  # must not raise
        return
    want_id = str(np.atleast_1d(g[f"{probe}__identifier"]).ravel()[0])
    with pytest.raises(MatlabError) as exc:
        _run(g, *varargin)
    assert exc.value.identifier == want_id, (
        f"{probe}: port raised {exc.value.identifier!r}, MATLAB raised {want_id!r}"
    )


@contextmanager
def _only(attr: str, value: Any) -> Iterator[None]:
    """Flip **one** named toggle, leaving every other defect replicated.

    ``fidelity("fixed")`` flips them all together, and that **confounds the measurement**.
    It is not a hypothetical: the first version of
    :func:`test_b18_changes_the_exception_and_never_a_number` used the global flag and the
    fixture stopped throwing altogether -- because B17's fixed arm resurrects a retry loop
    that moves the P peaks, so the beat B18 was aimed at was no longer near the end of the
    record. The test would have reported "B18's fixed arm does nothing", which is true of
    the *measurement* and false of the *fix*.

    Stage 7 learned this and wrote it down; Stage 8 re-learned it anyway. One toggle at a time.
    """
    previous = getattr(P, attr)
    setattr(P, attr, value)
    try:
        yield
    finally:
        setattr(P, attr, previous)


def _stack_name(g: dict[str, npt.NDArray[Any]], probe: str, frame: int = 0) -> str:
    """``ME.stack.name`` is a cellstr, so ``mat2npz`` expands it to ``__000``, ``__001``, ..."""
    return str(g[f"{probe}__stack_name__{frame:03d}"].item())


def _leads(record: str) -> list[Path]:
    return sorted(p / "P_Detection" for p in (DEEP / record).iterdir() if p.is_dir())


def _deep(lead: Path, tag: str) -> dict[str, npt.NDArray[Any]] | None:
    f = lead / f"P_Detection__{tag}.npz"
    if not f.exists():
        return None
    try:
        return _npz(f)
    except Exception:
        return None  # a truncated .npz in a 10 GB sweep is a real thing, not a test failure


def _top_two_tie(
    sum_sig: npt.NDArray[Any],
    d_sum: npt.NDArray[Any],
    rpeak: npt.NDArray[Any],
    on: npt.NDArray[Any],
    off: npt.NDArray[Any],
    i: int,
) -> bool:
    """Do the top two wavelet extrema of interval ``i`` agree to within :data:`TIE_RTOL`?"""
    d_i = d_sum[int(rpeak[i - 1]) - 1 : int(rpeak[i])]
    head, tail = d_i[:-1], d_i[1:]
    pos = np.flatnonzero((head >= 0) & (tail < 0)) + 1
    neg = np.flatnonzero((head < 0) & (tail >= 0)) + 1
    if pos.size + neg.size < 2:
        return False
    a = np.zeros((pos.size + neg.size, 6))
    a[:, 0] = np.concatenate([pos, neg]) + rpeak[i - 1]
    a[:, 1] = sum_sig[a[:, 0].astype(int) - 1]
    a[:, 3], a[:, 4] = on[i - 1], off[i - 1]
    a[:, 5] = np.abs(a[:, 1])
    a = msortrows(a, [-6, -1])
    return bool(a[0, 5] > 0 and abs(a[0, 5] - a[1, 5]) <= TIE_RTOL * a[0, 5] and a[0, 0] != a[1, 0])


# ======================================================================================
# Tier 1 -- MATLAB scalar semantics. The cheapest tests here, and the ones that decide the
# most branches. Every one of them is unbuyable after 2026-08-03.
# ======================================================================================


def test_cell2mat_drops_the_trailing_empty_cell() -> None:
    """`:256`. THE structural fact of this file: ``p`` has ``N-2`` rows, not ``N-1``.

    `:179` allocates ``cell(length(off), 3)`` = ``N-1`` rows; `:182` fills only ``N-2`` of
    them; ``cell2mat`` silently drops the last. A port that appends a row "for symmetry"
    shifts every downstream template-block index by one, and the failure surfaces 200 lines
    later. This is the test that would name it.
    """
    g = _npz(S8 / "matlab_semantics.npz")
    assert int(g["cell2mat_rows"].item()) == 2
    assert g["cell2mat_drops_trailing_empty"].shape == (2, 5)


def test_matlab_mean_collapses_a_one_row_matrix_to_a_scalar() -> None:
    """`:308`. ``mean(segments_fil)`` where ``segments_fil`` is 1 x 301 gives a **scalar**.

    NumPy's ``axis=0`` gives a 301-vector, is immune to `:328`'s crash, and would silently
    return an FPT where MATLAB dies. :func:`~ecgdeli.compat.mmean_rows` exists for this.
    """
    g = _npz(S8 / "matlab_semantics.npz")
    assert list(g["mean_row_size"].ravel()) == [1, 1]
    assert list(g["mean_matrix_size"].ravel()) == [1, 301]
    assert list(g["mean_empty_rows_size"].ravel()) == [1, 301]

    assert mmean_rows(np.zeros((1, 301))).size == 1  # scalar, as MATLAB
    assert mmean_rows(np.zeros((4, 301))).shape == (1, 301)
    assert mmean_rows(np.zeros((0, 301))).shape == (1, 301)
    assert np.isnan(mmean_rows(np.zeros((0, 301)))).all()


def test_mahal_on_a_zero_variance_score_returns_nan_and_does_not_throw() -> None:
    """`:306`. The plan expected a crash here. **There is none** -- measured.

    ``compat.mpca_mahal``'s ``(s - mean)**2 / var(s, ddof=1)`` is ``0/0`` on a rank-0 score,
    which is a silent NaN -- and that is *exactly* what MATLAB does. The feared hole in the
    port was not a hole. A dead lead dies four lines later, at `:329`; see B47.
    """
    g = _npz(S8 / "matlab_semantics.npz")
    assert bool(g["mahal_zero_var_ok"].item()), "MATLAB's mahal threw -- the port must too"
    assert np.isnan(g["mahal_zero_var"]).all()

    from ecgdeli.compat import mpca_mahal

    with np.errstate(invalid="ignore"):
        assert np.isnan(mpca_mahal(np.zeros((8, 20)))).all()


def test_the_empty_shape_rule_that_fabricates_p_waves(  # B48
) -> None:
    """`:190-192`. An **empty** search does not stay empty: `:192` GROWS it. See B48.

    Three regimes, all measured against MATLAB. This is the rule the port has to encode, and
    the reason a degenerate RR interval reports a P wave sitting on top of the QRS complex
    instead of reporting no P wave at all.
    """
    g = _npz(S8 / "semantics__empty_shapes.npz")

    # numel(d_i) == 1 -- EQUAL consecutive R peaks. Both finds are 1x0 -> concat 2x0 -> 2x3.
    assert list(g["deg_find_size"].ravel()) == [1, 0]
    assert list(g["deg_concat_size"].ravel()) == [2, 0]
    assert bool(g["deg_isempty_before"].item())
    assert list(g["deg_size_after"].ravel()) == [2, 3]
    assert not bool(g["deg_isempty_after"].item()), "the growth is what resurrects it"
    assert P._b48_phantom_rows(1) == 2

    # numel(d_i) == 2 -- ADJACENT R peaks. Both finds are 0x0 -> concat 0x0 -> 1x3.
    assert list(g["two_find_size"].ravel()) == [0, 0]
    assert list(g["two_size_after"].ravel()) == [1, 3]
    assert not bool(g["two_isempty_after"].item())
    assert P._b48_phantom_rows(2) == 1

    # numel(d_i) >= 3 -- the normal path. Finds are 0x1 -> concat 0x1 -> 0x3, still EMPTY.
    assert list(g["norm_find_size"].ravel()) == [0, 1]
    assert list(g["norm_size_after"].ravel()) == [0, 3]
    assert bool(g["norm_isempty_after"].item()), "only here does the `:205` fallback survive"
    assert P._b48_phantom_rows(3) == 0
    assert P._b48_phantom_rows(999) == 0


def test_the_widening_step_is_zero_below_50_hz() -> None:
    """`:173`. ``round(10e-3 * fs)`` is **0** for fs < 50, so the ``while`` never terminates.

    MATLAB hangs. The port raises -- the project's only deliberate deviation, because an
    unbounded loop cannot be golden-tested and no fixture can ever pin it.
    """
    g = _npz(S8 / "matlab_semantics.npz")
    assert int(g["round_10ms_fs20"].item()) == 0
    assert int(g["round_10ms_fs40"].item()) == 0
    assert int(g["round_10ms_fs50"].item()) == 1  # the first safe rate


# ======================================================================================
# Tier 1 -- the Gaussian band-pass, and the kernel that no checkpoint holds.
# ======================================================================================


@pytest.mark.parametrize("fs", [128, 200, 250, 257, 360, 500, 1000])
def test_the_gaussian_kernels_match_matlab(fs: int) -> None:
    """`:74-89`. The HIGH-PASS kernel is banked in **no** checkpoint on any corpus lead.

    ``h`` is rebound three times (`:77`, `:87`, `:129`) and ``@gauss_bp`` fires at `:90`,
    after the second -- so it banks the LOW-pass kernel. `@exit` banks the spline bank. The
    kernel the port actually needs survives nowhere, and is gated only by composition through
    ``filteredsignal``. That is erratum E29's shape exactly, and this is the test that closes
    it: Stage 8 bought the kernels directly.
    """
    from ecgdeli.compat import fspecial_gaussian, mconv_same

    g = _npz(S8 / "gauss_kernels.npz")
    t = f"fs{fs}"

    lg_hp = int(g[f"lg_hp_{t}"].item())
    h_hp = -fspecial_gaussian((lg_hp, 1), float(g[f"sigma_hp_{t}"].item())).ravel()
    h_hp[(lg_hp + 1) // 2 - 1] += 1.0  # `:78` -- the identity spike
    assert lg_hp % 2 == 1, "`:76` builds an ODD kernel by construction"
    np.testing.assert_allclose(h_hp, g[f"h_hp_{t}"].ravel(), rtol=0, atol=1e-15)

    lg_lp = int(g[f"lg_lp_{t}"].item())
    h_lp = fspecial_gaussian((lg_lp, 1), float(g[f"sigma_lp_{t}"].item())).ravel()
    np.testing.assert_allclose(h_lp, g[f"h_lp_{t}"].ravel(), rtol=0, atol=1e-15)

    # The composition. `round(8*sigma)` is EVEN at 257 and 500 -- exactly where MATLAB's
    # `conv(...,'same')` centre slice and NumPy's disagree by a sample (erratum E8).
    ref = g["ref"].ravel()
    np.testing.assert_allclose(mconv_same(ref, h_hp), g[f"conv_hp_{t}"].ravel(), atol=1e-14)
    np.testing.assert_allclose(mconv_same(ref, h_lp), g[f"conv_lp_{t}"].ravel(), atol=1e-14)
    assert bool(g[f"lg_lp_even_{t}"].item()) == (fs in (257, 500))


def test_the_even_kernel_is_where_mconv_same_earns_its_keep() -> None:
    """Erratum E8: the plan says the even-kernel trap fires at fs=500. It fires at 257 too."""
    g = _npz(S8 / "gauss_kernels.npz")
    even = {int(fs) for fs in g["rates"].ravel() if bool(g[f"lg_lp_even_fs{int(fs)}"].item())}
    assert even == {257, 500}, f"the even-kernel rates moved: {even}"


# ======================================================================================
# Tier 1 -- take_wt_max = 0. THE CENTREPIECE. The entire `else` half of search_p had ZERO
# ground truth before this stage: gen_goldens.m calls P_Detection with three arguments.
# ======================================================================================


TWM = sorted(p.stem for p in S8_FULL.glob("twm__*.npz")) if S8_FULL.exists() else []


@pytest.mark.skipif(not TWM, reason="run `make goldens` (Tier-2 stage8_full)")
@pytest.mark.parametrize("name", TWM)
def test_take_wt_max_zero_reproduces_matlab(name: str) -> None:
    """`:439-474`. Both interior arms, on 8 records x 2 leads x 7 sample rates.

    This is also the **only** fixture that can catch the file's nastiest mis-port: ``search_p``'s
    parameter is *named* ``filteredsignal`` but both call sites pass ``replaced_signal``.
    Under ``take_wt_max = 1`` the amplitude it writes is never read again, so wiring up the
    wrong signal is *invisible*. Here ``p(1,2)`` is load-bearing, and we compare all five
    columns of every ``search_p`` hit -- which is what makes the trap visible at all.
    """
    g = _fixture(name)
    assert g is not None
    for probe, twm in (("wtmax1", ()), ("wtmax0", (0,))):
        out = _run(g, *twm)
        gold = g[f"{probe}__FPT"].astype(np.float64)
        np.testing.assert_array_equal(
            out[:, 0:3], gold[:, 0:3], err_msg=f"{name}/{probe}: P columns differ"
        )


@pytest.mark.skipif(not TWM, reason="run `make goldens` (Tier-2 stage8_full)")
def test_the_take_wt_max_sweep_lights_both_arms_of_search_p() -> None:
    """A fixture that does not prove it reached its branch is decoration (Stage 4, B33).

    ``sign(wt_max(1,3))`` selects the arm, so the ``min`` half of ``search_p`` (`:457-470`)
    is reachable **only** on a lead with an inverted P wave. aVR is that lead, and it is why
    the sweep runs lead 4 as well as lead 1. Assert both arms actually fired.
    """
    n_max = n_min = 0
    for name in TWM:
        g = _fixture(name)
        assert g is not None
        arms = g["wtmax0__arms"].ravel()  # [take_wt_max, hits, n_max, n_min, n_clipped]
        assert int(arms[0]) == 0, f"{name}: take_wt_max is not 0"
        n_max += int(arms[2])
        n_min += int(arms[3])
    assert n_max > 0, "the `max` arm of search_p never fired -- the sweep proves nothing"
    assert n_min > 0, "the `min` arm never fired: add an inverted-P lead (aVR)"


# ======================================================================================
# Tier 1 -- the clip branches. Synthetic, and SEARCHED: measured over 3230 corpus beats,
# wt_max is NEVER within p_width of either end, so even a take_wt_max=0 corpus sweep leaves
# these four arms at zero.
# ======================================================================================


def test_the_left_clip_reports_the_wrong_sample() -> None:
    """B46. `:445` reconstructs ``2*wt_max - p_width + idx - 1`` for a window that starts at 1.

    So the correct answer is ``idx`` and the code returns something else. Banked: ``wt_max=17``
    at fs=1000 -> the argmax is at window index 1 -> the true sample is 1, and `:445` says 9.
    """
    for name in ("clip__left_max", "clip__left_min"):
        g = _fixture(name)
        assert g is not None
        assert int(g["clip__searchp__000__take_wt_max"].item()) == 0
        p_width = int(g["p_width"].item())
        fs = float(g["fs"].item())

        # Assert on ``search_p``'s OWN output, not on the finished FPT. The fixture's record
        # also happens to contain a near-tie on a LATER interval (see E37), so comparing the
        # whole FPT would fail for a reason that has nothing to do with the clip -- and would
        # then have to be xfailed, which would silently stop testing the clip at all. The
        # banked ``search_p`` hit is exact, and it is the actual claim.
        hit = int(g["clip__proof_hit"].item())
        wt_max = g[f"clip__searchp__{hit:03d}__wt_max"].ravel().astype(np.float64)
        want_p = g[f"clip__searchp__{hit:03d}__p"].ravel().astype(np.float64)
        assert int(wt_max[0]) - p_width < 0, f"{name}: wt_max is not in the clip zone"

        sig = _signal_of(g)
        filt = P._gauss_bandpass(sig, fs)
        rep, _ = Remove_QRST(filt, fs, g["FPT"].astype(np.float64))
        replaced = np.asarray(rep, dtype=np.float64).ravel(order="F")
        got = P._search_p(replaced, wt_max, fs, 0.0)
        np.testing.assert_allclose(got, want_p, atol=1e-9, err_msg=f"{name}: search_p output")

        # And the wrongness itself: `:445` does NOT return the window's argmax index, which
        # is what the correct reconstruction would give (the window starts at sample 1).
        true_idx = float(np.argmax(replaced[: int(wt_max[0]) + p_width]) + 1)
        if "min" in name:
            true_idx = float(np.argmin(replaced[: int(wt_max[0]) + p_width]) + 1)
        assert got[0] != true_idx, f"{name}: the clip reconstruction is not wrong -- re-read B46"
        with _only("_b46_search_p_clip", lambda: True):
            fixed = P._search_p(replaced, wt_max, fs, 0.0)
        assert fixed[0] == true_idx, "B46's fixed arm must return the window's own index"


def test_the_left_clip_can_go_non_positive_and_throw() -> None:
    """B46, second face. An unregistered live crash: `:445` goes <= 0 and `:454` reads it.

    fs=500, ``wt_max = 4``, ``p_width = 12`` -> ``p(1,1) = 2*4 - 12 + 1 - 1 = -5`` ->
    ``filteredsignal(-5)`` -> MATLAB:badsubscript at `:454`. Fixed-mode removes both faces.
    """
    g = _fixture("clip__left_crash_max")
    assert g is not None
    assert bool(g["clip__threw"].item())
    assert int(g["clip__proof_throw_line"].item()) == 454
    _assert_throws_like(g, "clip", 0)


def test_the_clip_guard_boundary_falls_through_to_index_zero() -> None:
    """B47. ``wt_max - p_width == 0`` makes `:443`'s strict ``< 0`` FALSE.

    Control lands in the ``else`` at `:449`, which slices ``filteredsignal(0 : 2*p_width)``.
    Index **zero**. A one-sample boundary between "wrong answer" (B46) and "crash".
    """
    g = _fixture("clip__boundary")
    assert g is not None
    assert int(g["clip__proof_throw_line"].item()) == 450
    _assert_throws_like(g, "clip", 0)


def test_a_right_clip_always_dies_in_segmentation() -> None:
    """Structural, and not a bug in the fixture: ``segmint`` is **6x** ``p_width`` at every rate.

    ``p_width = round(fs/40)``; ``segmint = round(0.15*fs)``. So a P peak within ``p_width`` of
    the end is necessarily within ``segmint`` of it, which necessarily takes `:294`'s branch,
    which **always** throws. search_p's right-clip arm is reachable; a record that reaches it
    can never produce a finished FPT. The banked ``search_p`` hit proves the arm ran; the
    throw is the rest of the golden.
    """
    g = _fixture("clip__right_max")
    assert g is not None
    fs = float(g["fs"].item())
    p_width = int(g["p_width"].item())
    segmint = int(g["segmint"].item())
    assert segmint > p_width, "if this ever fails, a right clip could survive -- re-derive"
    assert str(g["clip__proof_clip_side"].item()) == "right"
    assert bool(g["clip__threw"].item())
    assert int(g["clip__died_later_at"].item()) == 296
    _assert_throws_like(g, "clip", 0)
    assert round(0.15 * fs) == segmint


# ======================================================================================
# Tier 1 -- the segmentation branches, and B18's inertness.
# ======================================================================================


def test_the_left_pad_branch_runs_and_does_not_throw() -> None:
    """`:290`. Reached by **0 of 1849** corpus leads. Live, and it does not crash."""
    g = _fixture("seg__leftpad")
    assert g is not None
    assert int(g["leftpad__n_leftpad"].item()) >= 1, "the fixture missed its own branch"
    _assert_throws_like(g, "leftpad")
    out = _run(g)
    np.testing.assert_array_equal(out[:, 0:3], g["leftpad__FPT"].astype(np.float64)[:, 0:3])


def test_the_right_pad_branch_always_throws() -> None:
    """`:294`/`:296`. In block 1 (where B18 is silent) it throws subsassigndimmismatch.

    `:296` assigns ``sum_sig(p_pos-segmint : end)``, which is strictly SHORTER than the
    ``2*segmint+1`` left-hand side whenever the branch condition holds. `:297` is dead behind it.
    """
    g = _fixture("seg__rightpad_block1")
    assert g is not None
    assert int(g["rightpad__stack_line_pristine"].ravel()[0]) == 296
    _assert_throws_like(g, "rightpad")
    with pytest.raises(MatlabValueError) as exc:
        _run(g)
    assert exc.value.identifier == "MATLAB:subsassigndimmismatch"


def test_b18_changes_the_exception_and_never_a_number() -> None:
    """B18 is **INERT**. The register said "the wrong beat for every block after the first".

    True, but misleading: the wrong beat is always an *early* one, and an early beat never
    satisfies ``p + segmint > length(sum_sig)``. So in block ``a > 1`` the condition is FALSE
    where it should be TRUE, control falls to `:299`'s ``else``, and *that* throws
    badsubscript -- where the fixed arm would throw subsassigndimmismatch from `:296`.

    Same beat, same signal, **different exception, never a different number.** This fixture
    is the only thing in existence that can make that claim, and it is why B18's row in the
    Gate-C matrix is blank by construction rather than by oversight.
    """
    g = _fixture("seg__b18_numberit2")
    assert g is not None
    assert int(g["b18__numberit"].item()) == 2
    assert int(g["b18__stack_line_pristine"].ravel()[0]) == 299

    with pytest.raises(MatlabIndexError) as matlab_arm:
        _run(g)
    assert matlab_arm.value.identifier == "MATLAB:badsubscript"

    # ONE toggle. `fidelity("fixed")` also flips B17, whose fixed arm moves the P peaks and
    # walks the target beat away from the end of the record -- and then B18's fixed arm looks
    # like a no-op. It is not; the measurement was.
    with _only("_b18_block_local", lambda: True), pytest.raises(MatlabError) as fixed_arm:
        _run(g)
    assert fixed_arm.value.identifier == "MATLAB:subsassigndimmismatch", (
        "B18's fixed arm must reach `:296` -- if it agrees with the MATLAB arm, the toggle is dead"
    )


# ======================================================================================
# Tier 1 -- degenerate FPTs.
# ======================================================================================


@pytest.mark.parametrize("nbeats", [3, 4, 6, 53])
def test_degenerate_fpt_block_skipping(nbeats: int) -> None:
    """`:285`. A template block of exactly ONE beat is silently skipped.

    Its beat keeps ``Pon = Poff = 0``, and those zeros then poison `:404-406`'s medians (``S -
    0`` is an enormous outlier) -- which set the P waves of the FIRST and LAST beats of the
    whole record. One skipped block in the middle corrupts two beats at the ends.
    """
    g = _fixture(f"synth__nbeats{nbeats}")
    assert g is not None
    skipped = int(g["run__blocks_skipped"].item())
    assert skipped == (1 if nbeats in (3, 53) else 0), (
        f"nbeats={nbeats}: {skipped} blocks skipped -- the sp<=1 census moved"
    )
    _assert_throws_like(g, "run")
    if not bool(g["run__threw"].item()):
        out = _run(g)
        gold = g["run__FPT"].astype(np.float64)
        np.testing.assert_array_equal(
            np.nan_to_num(out[:, 0:3], nan=-9.0), np.nan_to_num(gold[:, 0:3], nan=-9.0)
        )


@pytest.mark.parametrize("nbeats", [1, 2])
def test_b41_takes_p_detection_down_through_remove_qrst(nbeats: int) -> None:
    """B41. `:98` calls ``Remove_QRST`` **unguarded**, and it throws on any FPT with < 3 beats.

    Stage 6 banked this at ``Remove_QRST``'s own frame. It is banked here with **P_Detection's**
    frame, because that is the line a user's traceback names.
    """
    g = _fixture(f"crash__b41_nbeats{nbeats}")
    assert g is not None
    assert _stack_name(g, "b41") == "Remove_QRST"
    _assert_throws_like(g, "b41")


# ======================================================================================
# Tier 1 -- the doors nothing else opens.
# ======================================================================================


def test_a_dead_lead_dies_at_329_not_in_mahal() -> None:
    """B47, second face. The plan expected ``mahal`` to crash. It does not; `:329` does.

    ``sum_sig == 0`` -> ``tsqreduced`` NaN -> ``acc`` all false -> ``meansegments_pos`` all NaN
    -> ``template_distribution`` NaN -> `:311`'s ``find`` is **empty** -> `:316`'s
    ``if [] >= segmint-1`` is FALSE, so the guard written for exactly this case cannot fire ->
    `:327` builds a 1x0 ``cumsum`` -> `:329`'s ``(end)`` throws.

    Four guards in a row that cannot fire, because ``if []`` is false.
    """
    g = _fixture("synth__flat_lead")
    assert g is not None
    assert bool(g["flat__threw"].item())
    assert int(g["flat__stack_line_pristine"].ravel()[0]) == 329, (
        "the dead-lead crash moved off `:329` -- re-read the empty-template cascade"
    )
    _assert_throws_like(g, "flat")


def test_the_empty_all_wt_max_fallback_is_reachable_on_a_dead_lead() -> None:
    """`:205`/`:247`. Zero of 1849 corpus leads reach it; a flat lead reaches it every interval.

    But only because a flat lead's RR intervals are LONG (the `>= 3` regime of B48). Shorten
    them and the phantom rows take over instead -- which is why B48 and this fallback are two
    halves of one story.
    """
    g = _fixture("synth__flat_lead")
    assert g is not None
    sig = _signal_of(g)
    assert np.all(sig == 0.0), "the dead-lead fixture is not dead"
    assert P._b48_phantom_rows(500) == 0  # a long interval keeps the fallback alive


def test_equal_r_peaks_fabricate_a_p_wave_on_the_qrs_complex() -> None:  # B48
    """B48, end to end. Two equal consecutive R peaks -> 2 phantom rows -> a P peak at the R peak.

    Not the `:205` "no P wave" fallback the author wrote for exactly this case -- that one is
    unreachable here, because `:192` grew the empty matrix back to life.
    """
    g = _fixture("synth__equal_rpeaks")
    assert g is not None
    rpeak = g["FPT"].astype(np.float64)[:, 5]
    dup = np.flatnonzero(np.diff(rpeak) == 0)
    assert dup.size == 1, "the fixture no longer has equal consecutive R peaks"

    out = _run(g)
    gold = g["equal_r__FPT"].astype(np.float64)
    np.testing.assert_array_equal(out[:, 0:3], gold[:, 0:3])
    # And the phantom P peak really does sit on the R peak.
    assert gold[int(dup[0]) + 1, 1] == rpeak[int(dup[0])]


def test_the_widening_loop_is_the_first_non_empty_x_in_the_project() -> None:
    """`:170-175`. ``x = find((on>off)==1)`` is EMPTY on all 1849 corpus lead-records.

    It is also the variable that **clobbers** the wavelet level from `:103` -- which is why
    ``@exit.x`` is an empty ``find`` result on every record and ``@wavelet.x`` is the only
    checkpoint that holds the real level (E28). Both facts, one fixture.
    """
    g = _fixture("synth__widening")
    assert g is not None
    assert g["widen__exit__x"].size > 0, "the fixture did not open `:170`"
    _assert_throws_like(g, "widen")


def test_off1_is_the_only_clamped_element() -> None:
    """`:165-167`. Only ``off(1)``. ``off(k>1)`` and all of ``on`` are unclamped."""
    g = _fixture("synth__off1_clamp")
    assert g is not None
    off = g["off1__intervals__off"].ravel().astype(float)
    assert off[0] == 1, "off(1) was not clamped"
    _assert_throws_like(g, "off1")


@pytest.mark.parametrize("fs", [20, 40])
def test_low_sample_rate_clamps_the_wavelet_level(fs: int) -> None:
    """`:103-107`. ``x = floor(log2(fs/2/7))`` is < 1 below 28 Hz and gets clamped to 1."""
    g = _fixture(f"synth__lowfs{fs}")
    if g is None:
        pytest.skip(f"fixture for fs={fs} was skipped (would have hung MATLAB)")
    assert int(g["lowfs__wavelet__x"].item()) == 1
    _assert_throws_like(g, "lowfs")


def test_too_many_arguments_returns_the_input_table_unchanged() -> None:
    """`:52-55`. NOT an error path. ``FPT`` is both the input's name and the output's.

    The bare ``return`` hands the caller's own table straight back, with no P wave in it and
    no way to detect that anything went wrong. A port that raises here is wrong.
    """
    g = _fixture("synth__too_many_args")
    assert g is not None
    assert not bool(g["toomany__threw"].item())
    assert bool(g["toomany__returns_input_unchanged"].item())
    out = _run(g, 0, 99)
    np.testing.assert_array_equal(out, g["FPT"].astype(np.float64))
    assert np.all(out[:, 0:3] == 0), "P columns must come back untouched"


def test_a_single_precision_signal_takes_b40s_only_door() -> None:
    """`:65-71`/`:93-95`. The cast-up-then-down round-trip, and B40 rides it into Remove_QRST.

    ``gen_goldens.m`` casts to double, so ``flagsingle`` is 0 on all 1849 corpus leads.
    """
    g = _fixture("synth__single")
    assert g is not None
    assert int(g["single__gauss_bp__flagsingle"].item()) == 1
    _assert_throws_like(g, "single")


def test_a_row_vector_is_silent_garbage_and_not_an_error() -> None:
    """``P_Detection`` neither validates nor transposes -- unlike ``T_Detection.m:56-59``.

    ``size(filteredsignal, 2)`` is then N, so `:79`'s loop convolves 1x1 scalars. No throw.
    Whatever MATLAB produced, the port must produce -- including the throw, if there is one.
    """
    g = _fixture("synth__row_vector")
    assert g is not None
    _assert_throws_like(g, "rowvec")


# ======================================================================================
# Tier 1 -- the committed regression net on real leads.
# ======================================================================================


T1 = sorted(p.stem for p in S8.glob("t1__*.npz")) if S8.exists() else []


@pytest.mark.skipif(not T1, reason="run `make goldens`")
@pytest.mark.parametrize("name", T1)
def test_tier1_real_leads(name: str) -> None:
    g = _fixture(name)
    assert g is not None
    lead = f"{g['record'].item()!s}/lead{int(g['lead'].item()):02d}"
    out = _run(g)
    gold = g["run__FPT"].astype(np.float64)
    if not np.array_equal(out[:, 0:3], gold[:, 0:3]):
        # The one Tier-1 lead that lands on a near-tie. Prove it IS one rather than
        # loosening the assertion -- a tolerance here would hide the next real bug.
        sig, fs = _signal_of(g), float(g["fs"].item())
        fpt = g["FPT"].astype(np.float64)
        filt = P._gauss_bandpass(sig, fs)
        rep, ant = Remove_QRST(filt, fs, fpt)
        sum_sig = P._wavelet(rep, sig.size, fs)
        on, off, rpeak, d_sum, _ = P._intervals(sum_sig, filt, fpt, ant, fs)
        ties = [
            i for i in range(1, int(off.size)) if _top_two_tie(sum_sig, d_sum, rpeak, on, off, i)
        ]
        assert ties, f"{lead} differs and it is NOT a near-tie -- that is a REAL BUG"
        pytest.xfail(f"{lead}: P peak undecidable (near-tie on interval(s) {ties}); see E37")


# ======================================================================================
# Tier 2 -- all 1849 corpus lead-records, stage by stage.
# ======================================================================================


@pytest.mark.slow
@pytest.mark.skipif(not DEEP_RECORDS, reason="run `make goldens-deep`")
@pytest.mark.parametrize("record", DEEP_RECORDS)
def test_deep_sweep_every_stage(record: str) -> None:
    """Replay every stage independently, so a failure names the stage that broke.

    The input FPT is reconstructed from ``@exit.FPT`` by zeroing columns 1-3 -- ``P_Detection``
    writes those and nothing else, and the row count never changes.
    """
    checked = 0
    for lead in _leads(record):
        ex = _deep(lead, "exit")
        wv = _deep(lead, "wavelet")
        iv = _deep(lead, "intervals")
        pk = _deep(lead, "p_peaks")
        if ex is None or wv is None or iv is None or pk is None:
            continue

        sig = ex["signal"].astype(np.float64)
        fs = float(ex["samplerate"].item())
        gold_fpt = ex["FPT"].astype(np.float64)
        fpt_in = gold_fpt.copy()
        fpt_in[:, 0:3] = 0.0

        # --- `:57-95`
        filt = P._gauss_bandpass(sig, fs)
        # --- `:98`
        rep, ant = Remove_QRST(filt, fs, fpt_in)
        np.testing.assert_allclose(
            np.asarray(rep).ravel(),
            wv["replaced_signal"].ravel(),
            atol=SIG_ATOL,
            err_msg=f"{lead}: replaced_signal",
        )
        assert abs(ant - float(wv["ant"].item())) < 1e-12, f"{lead}: ant"

        # --- `:100-149`. The project's ONLY gate on `mswt` with a raw, unnormalized bank.
        sum_sig = P._wavelet(rep, sig.size, fs)
        np.testing.assert_allclose(
            sum_sig, wv["sum_sig"].ravel(), atol=SIG_ATOL, err_msg=f"{lead}: sum_sig"
        )
        assert int(np.floor(np.log2(fs / 2 / 7))) == int(wv["x"].item()), f"{lead}: wavelet level"

        # --- `:151-179`. INTEGERS -- exact, no tolerance.
        on, off, rpeak, d_sum, _ = P._intervals(sum_sig, filt, fpt_in, ant, fs)
        np.testing.assert_array_equal(on, iv["on"].ravel(), err_msg=f"{lead}: on")
        np.testing.assert_array_equal(off, iv["off"].ravel(), err_msg=f"{lead}: off")
        np.testing.assert_array_equal(rpeak, iv["rpeak"].ravel(), err_msg=f"{lead}: rpeak")

        # --- `:181-260`. The row count is the cell2mat rule; assert it explicitly.
        p = P._search_intervals(
            np.asarray(rep, dtype=np.float64).ravel(order="F"),
            sum_sig,
            d_sum,
            np.diff(np.asarray(filt, dtype=np.float64), axis=0).ravel(order="F"),
            rpeak,
            on,
            off,
            fs,
            1.0,
        )
        assert p.shape[0] == gold_fpt.shape[0] - 2, f"{lead}: p has {p.shape[0]} rows, not N-2"
        np.testing.assert_array_equal(p.shape, pk["p"].shape, err_msg=f"{lead}: p shape")

        # --- the full function.
        out = P_Detection(sig, fs, fpt_in.copy())
        key = f"{record}/{lead.parent.name}"
        if key in KNOWN_TIE_LEADS:
            assert not np.array_equal(out[:, 0:3], gold_fpt[:, 0:3]), (
                f"{key} is pinned as a near-tie lead but now matches EXACTLY. That is good "
                f"news and a stale pin -- remove it from KNOWN_TIE_LEADS."
            )
        else:
            np.testing.assert_array_equal(
                out[:, 0:3], gold_fpt[:, 0:3], err_msg=f"{key}: P columns"
            )
        checked += 1

    if checked == 0:
        pytest.skip(f"{record}: no readable P_Detection checkpoints")


@pytest.mark.slow
@pytest.mark.skipif(not DEEP_RECORDS, reason="run `make goldens-deep`")
def test_the_sweep_really_covers_1849_lead_records() -> None:
    """Pin the count. A half-generated corpus must not quietly shrink the gate."""
    n = sum(1 for r in DEEP_RECORDS for lead in _leads(r) if _deep(lead, "exit") is not None)
    assert n == 1849, f"only {n} readable P_Detection lead-records; expected exactly 1849"


@pytest.mark.slow
@pytest.mark.skipif(not DEEP_RECORDS, reason="run `make goldens-deep`")
def test_the_p_peak_is_numerically_undecidable_on_some_beats() -> None:
    """**Stage 8's headline, and the reason its written gate was unachievable.** See E37.

    `:203` sorts the wavelet extrema by ``|amplitude|`` and the winner becomes the P peak.
    When the top two agree to within a few ULP the winner is decided by float noise -- in
    MATLAB too. Measured: **41 of 24,876 beats** sit in that regime, on **35 of 1849** leads,
    and on **21** of them the coin lands the other way for the port.

    This test pins that set exactly. It is deliberately NOT a tolerance: loosening the
    comparison to "close enough" would have hidden **B48**, a real bug that moved a P peak by
    30 samples, inside the same noise band. An exact pin fails loudly when anything moves.
    """
    differing: set[str] = set()
    for record in DEEP_RECORDS:
        for lead in _leads(record):
            ex = _deep(lead, "exit")
            if ex is None:
                continue
            sig = ex["signal"].astype(np.float64)
            fs = float(ex["samplerate"].item())
            gold = ex["FPT"].astype(np.float64)
            fpt_in = gold.copy()
            fpt_in[:, 0:3] = 0.0
            out = P_Detection(sig, fs, fpt_in.copy())
            if not np.array_equal(out[:, 0:3], gold[:, 0:3]):
                differing.add(f"{record}/{lead.parent.name}")

    assert differing == set(KNOWN_TIE_LEADS), (
        f"the undecidable set moved.\n"
        f"  newly differing (INVESTIGATE -- these may be real bugs): "
        f"{sorted(differing - set(KNOWN_TIE_LEADS))}\n"
        f"  no longer differing (good news; update the pin): "
        f"{sorted(set(KNOWN_TIE_LEADS) - differing)}"
    )


# ======================================================================================
# The end-to-end gate Stage 8 unlocks. `'all'` is Annotate_ECG_Multi's DEFAULT flag, so
# until this stage the toolbox's default entry point had never been gated end to end by
# this project -- it raised NotImplementedError.
# ======================================================================================


E2E = sorted(p.stem for p in S8_FULL.glob("e2e__*.npz")) if S8_FULL.exists() else []

#: ``qtdb__sel104`` lead 1, beat 2 is an **exact** tie in the port (the two candidates'
#: ``|amp|`` are bit-identical) and a 1-ULP separation in MATLAB. See
#: :func:`test_a_one_ulp_tie_can_change_the_number_of_beats`, which is where the real
#: consequence lives -- this is not merely "one P peak moved".
KNOWN_TIE_E2E = frozenset({"e2e__qtdb__sel104"})


@pytest.mark.slow
@pytest.mark.skipif(not E2E, reason="run `make goldens` (Tier-2 stage8_full)")
@pytest.mark.parametrize("name", E2E)
@pytest.mark.parametrize("flag", ["all", "PQRST", "PQRS", "P", "PT"])
def test_annotate_ecg_multi_end_to_end(name: str, flag: str) -> None:
    """``Annotate_ECG_Multi(x, fs, flag)`` reproduces **both** outputs, for all five P flags.

    ``'all'`` is the **default** flag, so until this stage the toolbox's own entry point had
    never been gated end to end by this project: it raised ``NotImplementedError``.

    Four records, not one, and the reason is erratum E24: on a clean 12-lead every lead sees
    every beat, so a 12-lead record cannot see B35's fabricated cross-channel median row. The
    2-lead records at 250/360 Hz are where the leads actually disagree.

    **B34 goes live here.** ``Sync_Beats``'s ``round(median(...))`` reductions have no ``> 0``
    mask, so a lead that found no P contributes its ``0`` sentinel to the consensus. It is
    latent for *parity* (the goldens carry MATLAB's own B34-afflicted output, so matching them
    is the claim) and it becomes a *correctness* problem in Stage 10.
    """
    from ecgdeli._matlab.processing.annotate_ecg_multi import Annotate_ECG_Multi

    g = _fixture(name)
    assert g is not None
    if bool(g[f"{flag}__threw"].item()):
        pytest.skip(f"{name}/{flag}: MATLAB threw ({g[f'{flag}__identifier']})")
    if name in KNOWN_TIE_E2E:
        pytest.xfail(f"{name}: a 1-ULP tie changes the beat count; see E37 and the test below")

    sig = g["signal"].astype(np.float64)
    fs = float(g["fs"].item())
    mc, cell = Annotate_ECG_Multi(sig, fs, flag)

    gold_mc = g[f"{flag}__FPT_MultiChannel"].astype(np.float64)
    assert mc.shape == gold_mc.shape, f"{name}/{flag}: FPT_MultiChannel shape"
    np.testing.assert_array_equal(mc, gold_mc, err_msg=f"{name}/{flag}: FPT_MultiChannel")

    assert len(cell) == int(g[f"{flag}__nleads"].item())
    for k, got in enumerate(cell, start=1):
        want = g[f"{flag}__FPT_Cell_{k:02d}"].astype(np.float64)
        np.testing.assert_array_equal(got, want, err_msg=f"{name}/{flag}: FPT_Cell{{{k}}}")


@pytest.mark.slow
@pytest.mark.skipif(not E2E, reason="run `make goldens` (Tier-2 stage8_full)")
def test_a_one_ulp_tie_can_change_the_number_of_beats() -> None:
    """**E37's real teeth, and they are much sharper than "a P peak moved".**

    ``qtdb__sel104``, lead 1, beat 2: two wavelet extrema (samples 58 and 90) whose ``|amp|``
    is **bit-identical** in the port and separated by ~1 ULP in MATLAB. `:203`'s
    ``sortrows(..., [-6 -1])`` breaks the port's exact tie by *descending position* and takes
    90; MATLAB's 1-ULP edge takes 58. From there:

    1. ``Sync_Beats.m:130`` takes the cross-channel median of the P peak: MATLAB
       ``round(median([58, 147])) = 103``; the port ``round(median([90, 147])) = 119``.
    2. ``Check_Position_ECG_Waves.m:62`` requires beat *i*'s last peak to precede beat
       *i+1*'s first: beat 1's T peak is 114. ``114 < 103`` is **false**, so MATLAB
       **removes beat 1 entirely**. ``114 < 119`` is true, so the port keeps it.
    3. The final ``FPT_MultiChannel`` therefore has **5 rows in MATLAB and 6 in the port.**

    So the undecidability is *not* confined to columns 1-3. It propagates through the
    cross-channel vote into the beat count itself.

    And note what made it visible: ``Check_Position_ECG_Waves.m:51`` guards on
    ``sum(FPT,1) > 0``, so on a QRS-only or QRS+T table the P column is all-zero, the guard
    selects fewer than two waves, and **the whole function is a no-op**. Stage 5 measured it
    as invisible to all real data and could only test it synthetically. Stage 8 populates the
    P column, and on its very first real record it deletes a beat. A function that has been
    dead for eight stages is now load-bearing.
    """
    from ecgdeli._matlab.processing.annotate_ecg_multi import Annotate_ECG_Multi

    g = _fixture("e2e__qtdb__sel104")
    assert g is not None
    sig = g["signal"].astype(np.float64)
    fs = float(g["fs"].item())

    # QRS+T alone: the P column is zero, Check_Position_ECG_Waves is a no-op, and the port
    # agrees with MATLAB exactly (Stage 7 gated it: `stage7/qrst__qtdb__sel104`).
    mc_qrst, _ = Annotate_ECG_Multi(sig, fs, "QRST")
    assert mc_qrst.shape[0] == 6

    # Add P, and MATLAB loses a beat that the port keeps.
    mc_all, _ = Annotate_ECG_Multi(sig, fs, "all")
    gold = g["all__FPT_MultiChannel"].astype(np.float64)
    assert gold.shape[0] == 5, "the golden no longer has 5 beats -- re-derive this whole test"
    assert mc_all.shape[0] == 6, "the port no longer keeps 6 -- the tie broke the other way"

    # And it really is an EXACT tie, not an approximation. Prove it rather than assert it.
    from ecgdeli._matlab.processing import QRS_Detection, Sync_Beats, T_Detection

    cell = [QRS_Detection(sig[:, i], fs) for i in range(sig.shape[1])]
    _, cell = Sync_Beats(cell, fs)
    cell = [T_Detection(sig[:, i], fs, cell[i]) for i in range(sig.shape[1])]

    lead0 = sig[:, 0]
    filt = P._gauss_bandpass(lead0, fs)
    rep, ant = Remove_QRST(filt, fs, cell[0])
    sum_sig = P._wavelet(rep, lead0.size, fs)
    on, off, rpeak, d_sum, _ = P._intervals(sum_sig, filt, cell[0], ant, fs)
    assert _top_two_tie(sum_sig, d_sum, rpeak, on, off, 1), (
        "lead 1 / beat 2 is no longer a near-tie -- the whole mechanism above is stale"
    )
