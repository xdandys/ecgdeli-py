"""Stage 9 -- ``Create_Template``.

Off the hot path, ported under D2. Its four outputs (``Template``, ``posRpeak``,
``ampRpeak``, ``Template_matrix``) are banked for the three **runnable** forms -- ``'ECG'``,
``'QRS'`` and the ``[L1 L2]`` length override -- driven across the corpus. Measured:
**0 mismatches on 436 corpus lead-records** and 8/8 committed.

The non-runnable / defect paths:

* **B8** -- the documented default call ``Create_Template(sig, fs, FPT)`` throws
  ``MATLAB:cellRefFromNonCell`` (a char ``varargin`` brace-indexed at `:70`).
* **``< 3`` beats** -- no size guard, so `:102` indexes a zero-column ``X`` and throws
  ``MATLAB:badsubscript``.
* **B22** -- the ``'QRS'`` template's matrix is never de-meaned; the fix moves it (435 of 436
  corpus leads, 8 of 8 committed).
* **B21** and the **``randn`` path** -- both dead / untestable-by-golden (kept as tripwires).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from ecgdeli._errors import MatlabError
from ecgdeli._matlab.processing import Create_Template
from ecgdeli._matlab.processing import create_template as CT  # noqa: N812

from .conftest import GOLDEN_DIR, GOLDEN_FULL_DIR, assert_close

S9 = GOLDEN_DIR / "stage9"
S9_FULL = GOLDEN_FULL_DIR / "stage9"

#: The three runnable forms, keyed by the golden's field prefix.
FORMS: dict[str, tuple[object, ...]] = {
    "ct_ecg": ("ECG",),
    "ct_qrs": ("QRS",),
    "ct_len": ("ECG", np.array([80.0, 160.0])),
}


def _sweeps(root: Path) -> list[Path]:
    return sorted(root.glob("sweep__*.npz")) if root.exists() else []


TIER1 = _sweeps(S9)
TIER2 = _sweeps(S9_FULL)


def _load(path: Path) -> dict[str, npt.NDArray[Any]]:
    with np.load(path, allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


def _inputs(
    g: dict[str, npt.NDArray[Any]],
) -> tuple[npt.NDArray[np.float64], float, npt.NDArray[np.float64]]:
    return g["signal"].ravel(), float(g["fs"].reshape(-1)[0]), g["FPT"].astype(np.float64)


@contextmanager
def _only(attr: str, value: Callable[[], Any]) -> Iterator[None]:
    """Flip **one** named toggle in ``create_template``."""
    previous = getattr(CT, attr)
    setattr(CT, attr, value)
    try:
        yield
    finally:
        setattr(CT, attr, previous)


def _assert_form_matches(
    g: dict[str, npt.NDArray[Any]], tag: str, args: tuple[object, ...]
) -> None:
    if bool(g.get(f"{tag}_threw", np.array(False)).reshape(-1)[0]):
        pytest.skip(f"{tag} threw in MATLAB on this record")
    sig, fs, fpt = _inputs(g)
    template, pos_r, amp_r, matrix = Create_Template(sig, fs, fpt, *args)
    assert_close(template.ravel(), g[f"{tag}_Template"].ravel(), what=f"{tag} Template")
    assert int(pos_r) == int(g[f"{tag}_posRpeak"].reshape(-1)[0]), f"{tag} posRpeak"
    assert_close(amp_r, g[f"{tag}_ampRpeak"].reshape(-1)[0], what=f"{tag} ampRpeak")
    gmatrix = np.atleast_2d(g[f"{tag}_Template_matrix"])
    assert matrix.shape == gmatrix.shape, f"{tag} matrix shape {matrix.shape} != {gmatrix.shape}"
    if matrix.size:
        assert_close(matrix, gmatrix, what=f"{tag} Template_matrix")


# --------------------------------------------------------------------------------------
# 1 + 2. The parity sweep, all three runnable forms.
# --------------------------------------------------------------------------------------


@pytest.mark.skipif(not TIER1, reason="Tier-1 stage9 goldens missing; run `make goldens`")
@pytest.mark.parametrize("path", TIER1, ids=[p.stem for p in TIER1])
@pytest.mark.parametrize("tag", list(FORMS))
def test_tier1_create_template_matches_matlab(path: Path, tag: str) -> None:
    _assert_form_matches(_load(path), tag, FORMS[tag])


@pytest.mark.slow
@pytest.mark.skipif(not TIER2, reason="Tier-2 stage9 goldens not generated; run `make goldens`")
@pytest.mark.parametrize("path", TIER2, ids=[p.stem for p in TIER2])
@pytest.mark.parametrize("tag", list(FORMS))
def test_tier2_create_template_matches_matlab(path: Path, tag: str) -> None:
    _assert_form_matches(_load(path), tag, FORMS[tag])


# --------------------------------------------------------------------------------------
# 3. Group C -- the throws.
# --------------------------------------------------------------------------------------


def test_b8_the_documented_default_call_cannot_run() -> None:
    """`:55-56` -> `:70`. ``Create_Template(sig, fs, FPT)`` throws ``MATLAB:cellRefFromNonCell``.

    B8 throws before the signal is ever read, so a valid committed lead stands in for the
    call; the identifier is pinned by the crash golden.
    """
    want = str(np.atleast_1d(_load(S9 / "crash__b8_default.npz")["b8_identifier"]).ravel()[0])
    sig, fs, fpt = _inputs(_load(TIER1[0]))
    with pytest.raises(MatlabError) as exc:
        Create_Template(sig, fs, fpt)  # no type arg -> the documented default
    assert exc.value.identifier == want == "MATLAB:cellRefFromNonCell"


@pytest.mark.parametrize("nbeats", [1, 2])
def test_fewer_than_three_beats_throws_badsubscript(nbeats: int) -> None:
    """No size guard: `:102` indexes column 1 of a zero-column ``X`` and throws."""
    g = _load(S9 / f"crash__ct_nbeats{nbeats}.npz")
    assert bool(g["sb_threw"].reshape(-1)[0])
    want = str(np.atleast_1d(g["sb_identifier"]).ravel()[0])
    sig, fs, fpt = _inputs(g)
    with pytest.raises(MatlabError) as exc:
        Create_Template(sig, fs, fpt, "ECG")
    assert exc.value.identifier == want == "MATLAB:badsubscript"


def test_an_unrecognised_template_type_is_rejected() -> None:
    g = _load(TIER1[0])
    sig, fs, fpt = _inputs(g)
    with pytest.raises(MatlabError):
        Create_Template(sig, fs, fpt, "not-a-type")


# --------------------------------------------------------------------------------------
# 4. The fixed-mode gate -- B22, count pinned.
# --------------------------------------------------------------------------------------


def _b22_moves(paths: list[Path]) -> int:
    moved = 0
    for path in paths:
        g = _load(path)
        sig, fs, fpt = _inputs(g)
        _, _, _, matlab_m = Create_Template(sig, fs, fpt, "QRS")
        with _only("_b22_demean_matrix", lambda: True):
            _, _, _, fixed_m = Create_Template(sig, fs, fpt, "QRS")
        if matlab_m.size and not np.allclose(matlab_m, fixed_m, rtol=1e-9, atol=1e-12):
            moved += 1
    return moved


def test_b22_fixed_arm_demeans_the_qrs_matrix_on_every_committed_lead() -> None:
    """`:224` subtracts ``mean(Template)`` (~0), so the matrix is never de-meaned; the fix
    subtracts its own per-column mean, which moves all 8 committed ``'QRS'`` matrices."""
    assert _b22_moves(TIER1) == len(TIER1) == 8


@pytest.mark.slow
@pytest.mark.skipif(not TIER2, reason="Tier-2 stage9 goldens not generated; run `make goldens`")
def test_b22_fixed_arm_moves_exactly_435_corpus_leads() -> None:
    assert _b22_moves(TIER2) == 435


# --------------------------------------------------------------------------------------
# 5. Tripwires -- the dead B21 branch and the untestable randn path.
# --------------------------------------------------------------------------------------


def test_the_dead_b21_branch_is_present() -> None:
    """B21 (`:187`) is dead (``any(T2>=Th)`` is always true) but must stay transliterated."""
    src = Path(CT.__file__).read_text()
    assert "PARITY(B21)" in src
    assert "_mean_columns_by_beat_number" in src


def test_the_randn_path_is_present_and_untestable() -> None:
    """`:136` is the repo's only ``randn`` -- random values, so no value golden can pin it;
    only its deterministic scalar outputs are defined. Keep the branch, keep it documented."""
    src = Path(CT.__file__).read_text()
    assert "np.random.randn" in src
    assert "untestable-by-golden" in src


def test_the_poincare_rotation_is_inherited_not_respelled() -> None:
    """E27: `:102`'s ``*1/sqrt(2)*`` is a division. The module must import the shared
    ``poincare_score`` rather than spell the rotation itself (which invites the multiply)."""
    src = Path(CT.__file__).read_text()
    assert "from ecgdeli._matlab.processing._shared import poincare_score" in src
    # The rotation is never spelled locally -- no `sqrt` in the code means no re-derivation
    # (and hence no chance of the multiply-by-reciprocal that E27 forbids).
    assert "np.sqrt" not in src


# --------------------------------------------------------------------------------------
# 6. The MATLAB scalar semantics that pin the dead-code reasoning.
# --------------------------------------------------------------------------------------


def test_matlab_scalar_semantics() -> None:
    g = _load(S9 / "matlab_semantics.npz")
    assert float(g["all_empty"].reshape(-1)[0]) == 1.0  # all([]) is TRUE -> B14/B21 dead
    assert float(g["q15_le_max"].reshape(-1)[0]) == 1.0  # quantile(.,0.15) <= max -> :187 dead
    assert str(np.atleast_1d(g["b8_identifier"]).ravel()[0]) == "MATLAB:cellRefFromNonCell"
    # sort is stable and ascending, index 1-based -- the tie keeps input order.
    np.testing.assert_array_equal(g["sort_idx"].reshape(-1), [2, 4, 1, 3, 5])
    np.testing.assert_array_equal(g["round_half_away"].reshape(-1), [3, -3, 1, 2])
