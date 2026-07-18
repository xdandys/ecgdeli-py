"""Stage 9 -- ``create_template``.

Off the hot path (ported under D2, nothing in ECGdeli calls it), so it has no coverage from
``test_regression``. Driven here on real oracle leads across its three runnable forms -- ``'ECG'``,
``'QRS'`` and the ``[L1 L2]`` length override -- with a frozen scalar pin on one lead (its only
guard now that MATLAB is gone). The defect paths (B8's documented default call, the <3-beat
crash, B22's un-de-meaned matrix) are driven on real FPTs; the ``randn`` path and the E27
rotation stay source-grep tripwires.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from ecgdeli._errors import MatlabError
from ecgdeli._fidelity import only_fix
from ecgdeli.compat import mround, msort
from ecgdeli.core.processing import create_template, detect_qrs, detect_t
from ecgdeli.core.processing._shared import poincare_score
from tests._synth import real_ecg

# The create_template module's own source, for the two source-grep tripwires below. Resolved via
# find_spec (not `<module>.__file__`) because the package re-exports the `create_template` function
# under the module's name, shadowing the submodule attribute.
_ct_spec = importlib.util.find_spec("ecgdeli.core.processing.create_template")
assert _ct_spec is not None and _ct_spec.origin is not None
_CT_SOURCE = Path(_ct_spec.origin).read_text()

#: The three runnable forms, and the extra positional args each needs.
FORMS: dict[str, tuple[object, ...]] = {
    "ECG": ("ECG",),
    "QRS": ("QRS",),
    "len": ("ECG", np.array([80.0, 160.0])),
}


def _delineated(x: npt.NDArray[np.float64], fs: float) -> npt.NDArray[np.float64]:
    return detect_t(x, fs, detect_qrs(x, fs))


def _ludb_lead0() -> tuple[npt.NDArray[np.float64], float, npt.NDArray[np.float64]]:
    sig, fs = real_ecg("ludb__data_1")
    x = sig[:, 0]
    return x, fs, _delineated(x, fs)


# --------------------------------------------------------------------------------------
# 1. The runnable forms, over real leads + a frozen pin.
# --------------------------------------------------------------------------------------


def test_the_runnable_forms_produce_well_formed_templates() -> None:
    """Every form returns a template whose R peak is inside it, a finite amplitude, and a
    two-column template matrix with as many rows as the template.
    """
    checked = 0
    # ptbdb has few Poincare survivors, so it exercises the looser-selection arm; incart has
    # many, so it takes the normal one -- both are needed for branch coverage.
    for record_id in ("ludb__data_1", "mitdb__106", "incartdb__I01", "ptbdb__patient104_s0306lre"):
        sig, fs = real_ecg(record_id)
        for lead in range(min(sig.shape[1], 2)):
            x = sig[:, lead]
            fpt = _delineated(x, fs)
            if fpt.shape[0] < 3:
                continue
            for args in FORMS.values():
                template, pos_r, amp_r, matrix = create_template(x, fs, fpt, *args)
                assert 1 <= int(pos_r) <= template.size
                assert np.isfinite(amp_r)
                # The matrix stacks the per-beat templates: one row per sample, one column
                # per beat used, so its row count matches the averaged template's length.
                assert matrix.shape[0] == template.size
                checked += 1
    assert checked > 0


@pytest.mark.parametrize(("tag", "pos_r", "amp_r", "length"), [
    ("ECG", 220, 0.8822516594733391, 658),
    ("QRS", 41, 0.7969417735042734, 96),
    ("len", 81, 0.9267215322713247, 241),
])  # fmt: skip
def test_create_template_matches_its_frozen_output(
    tag: str, pos_r: int, amp_r: float, length: int
) -> None:
    """The regression pin. Captured from the current validated core on LUDB data_1 lead 1."""
    x, fs, fpt = _ludb_lead0()
    template, got_pos, got_amp, matrix = create_template(x, fs, fpt, *FORMS[tag])
    assert int(got_pos) == pos_r
    assert float(got_amp) == amp_r
    assert template.size == length
    assert matrix.shape == (length, 2)


# --------------------------------------------------------------------------------------
# 2. Group C -- the throws.
# --------------------------------------------------------------------------------------


def test_b8_the_documented_default_call_cannot_run() -> None:
    """`:55-56` -> `:70`. ``create_template(sig, fs, FPT)`` -- the documented default, with no
    type argument -- brace-indexes a char ``varargin`` and throws ``MATLAB:cellRefFromNonCell``.
    """
    x, fs, fpt = _ludb_lead0()
    with pytest.raises(MatlabError) as exc:
        create_template(x, fs, fpt)
    assert exc.value.identifier == "MATLAB:cellRefFromNonCell"


@pytest.mark.parametrize("nbeats", [1, 2])
def test_fewer_than_three_beats_throws_badsubscript(nbeats: int) -> None:
    """No size guard: `:102` indexes column 1 of a zero-column ``X`` and throws."""
    x, fs, fpt = _ludb_lead0()
    with pytest.raises(MatlabError) as exc:
        create_template(x, fs, fpt[:nbeats], "ECG")
    assert exc.value.identifier == "MATLAB:badsubscript"


def test_an_unrecognised_template_type_is_rejected() -> None:
    x, fs, fpt = _ludb_lead0()
    with pytest.raises(MatlabError):
        create_template(x, fs, fpt, "not-a-type")


# --------------------------------------------------------------------------------------
# 3. The fixed-mode gate -- B22.
# --------------------------------------------------------------------------------------


def test_b22_fixed_arm_demeans_the_qrs_matrix() -> None:
    """`:224` subtracts ``mean(Template)`` (~0), so the ``'QRS'`` matrix is never de-meaned; the
    fix subtracts its own per-column mean, which moves the matrix. Asserted as a delta between
    the two arms -- no golden needed.
    """
    x, fs, fpt = _ludb_lead0()
    _, _, _, matlab_m = create_template(x, fs, fpt, "QRS")
    with only_fix("B22"):
        _, _, _, fixed_m = create_template(x, fs, fpt, "QRS")
    assert matlab_m.size
    assert not np.allclose(matlab_m, fixed_m, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(fixed_m - fixed_m.mean(axis=0), fixed_m, atol=1e-9)


# --------------------------------------------------------------------------------------
# 4. Tripwires -- the untestable randn path and the E27 rotation.
# --------------------------------------------------------------------------------------


def test_the_randn_path_is_present_and_untestable() -> None:
    """`:136` is the repo's only ``randn`` -- random values, so no value pin can guard it; keep
    the branch, keep it documented."""
    assert "np.random.randn" in _CT_SOURCE
    assert "untestable-by-golden" in _CT_SOURCE


def test_the_poincare_rotation_is_inherited_not_respelled() -> None:
    """E27: ``*1/sqrt(2)*`` is a division. The module must import the shared ``poincare_score``
    rather than spell the rotation itself (which invites the multiply-by-reciprocal)."""
    assert poincare_score is not None  # imported, so a respelling would be dead weight
    assert "from ecgdeli.core.processing._shared import poincare_score" in _CT_SOURCE
    assert "np.sqrt" not in _CT_SOURCE, "the rotation must not be re-derived locally"


# --------------------------------------------------------------------------------------
# 5. The MATLAB scalar semantics that pin the dead-code reasoning.
# --------------------------------------------------------------------------------------


def test_matlab_scalar_semantics() -> None:
    """The scalar facts B14/B21's deadness proofs rest on, asserted through the compat
    primitives that replicate them -- no golden required.
    """
    assert bool(np.any(np.zeros(0) > 0)) is False  # any([]) is False
    assert bool(np.all(np.zeros(0) > 0)) is True  # all([]) is TRUE -> B14/B21 dead

    # sort is stable and ascending, index 1-based -- a tie keeps input order.
    _, idx = msort(np.array([3.0, 1.0, 5.0, 1.0, 9.0]))
    np.testing.assert_array_equal(idx, [2, 4, 1, 3, 5])

    # round is half-away-from-zero.
    np.testing.assert_array_equal(mround(np.array([2.5, -2.5, 0.5, 1.5])), [3, -3, 1, 2])
