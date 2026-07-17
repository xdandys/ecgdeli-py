"""Stage 9 -- ``Check_T_Wave``.

Off the hot path: nothing in ECGdeli calls it, so it has no coverage from ``test_regression``.
It is driven here the way the toolbox would if it did -- each real lead is QRS- and T-detected,
then ``Check_T_Wave`` re-delineates the T wave -- and its columns 9-12 (L point, T onset, T
peak, T offset) are checked for structural well-formedness across the oracle records, plus a
frozen regression pin on one lead (its only guard against silent drift now that MATLAB is gone).
"""

from __future__ import annotations

import warnings

import numpy as np
import numpy.typing as npt
import pytest

from ecgdeli._errors import MatlabValueError
from ecgdeli._matlab.processing import Check_T_Wave, QRS_Detection, T_Detection
from ecgdeli._matlab.processing import check_t_wave as CTW  # noqa: N812
from tests._synth import real_ecg

ORACLE_RECORDS = [
    "mitdb__106", "qtdb__sel100", "edb__e0103", "incartdb__I01",
    "ludb__data_1", "nstdb__118e06", "ptbxl__records500_00000_00001_hr",
]  # fmt: skip


def _delineated(x: npt.NDArray[np.float64], fs: float) -> npt.NDArray[np.float64]:
    """A QRS+T FPT for one lead -- the input ``Check_T_Wave`` re-delineates."""
    fpt = QRS_Detection(x, fs)
    return T_Detection(x, fs, fpt)


# --------------------------------------------------------------------------------------
# The parity path, over real leads.
# --------------------------------------------------------------------------------------


def test_check_t_wave_produces_well_formed_t_columns() -> None:
    """On every oracle lead with enough beats, columns 9-12 come back populated and inside the
    signal, leaving the QRS columns untouched. This exercises the wavelet, the polarity vote,
    the peak refinement and the delineation transitively.
    """
    checked = 0
    for record_id in ORACLE_RECORDS:
        sig, fs = real_ecg(record_id)
        for lead in range(sig.shape[1]):
            x = sig[:, lead]
            fpt = _delineated(x, fs)
            if fpt.shape[0] < 3:
                continue
            out = Check_T_Wave(x, fs, fpt)
            assert out.shape == fpt.shape
            tcols = out[:, 8:12]
            assert np.count_nonzero(tcols) > 0, f"{record_id} lead {lead}: no T columns filled"
            assert np.all(tcols >= 0) and np.all(tcols <= x.size + 1), "T positions out of range"
            np.testing.assert_array_equal(out[:, :8], fpt[:, :8], err_msg="QRS columns moved")
            checked += 1
    assert checked > 0


def test_check_t_wave_matches_its_frozen_output_on_one_lead() -> None:
    """The regression pin. Captured from the current validated core on LUDB data_1 lead 1; it
    is the only guard on this off-pipeline function's exact output.
    """
    sig, fs = real_ecg("ludb__data_1")
    out = Check_T_Wave(sig[:, 0], fs, _delineated(sig[:, 0], fs))
    want = np.array(
        [[43, 45, 223, 265], [746, 797, 878, 913], [1427, 1479, 1559, 1597],
         [2085, 2137, 2213, 2279], [2728, 2780, 2858, 2933], [3398, 3449, 3528, 3570],
         [4500, 4998, 4999, 5000]]
    )  # fmt: skip
    np.testing.assert_array_equal(out[:, 8:12].astype(int), want)


# --------------------------------------------------------------------------------------
# Group C -- the degenerate paths.
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("nbeats", [1, 2])
def test_fewer_than_three_beats_returns_an_empty_table(nbeats: int) -> None:
    """`:60-64`. Fewer than three beats returns an EMPTY FPT -- a documented non-crash."""
    sig, fs = real_ecg("ludb__data_1")
    fpt = _delineated(sig[:, 0], fs)[:nbeats]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = Check_T_Wave(sig[:, 0], fs, fpt)
    assert out.size == 0


def test_a_non_vector_signal_is_rejected() -> None:
    with pytest.raises(MatlabValueError):
        Check_T_Wave(np.zeros((4, 4)), 500.0, np.zeros((5, 13)))


# --------------------------------------------------------------------------------------
# The S-wave L-point arm (B20's misplaced parenthesis).
# --------------------------------------------------------------------------------------


def test_b20_reaches_the_s_wave_l_point_arm() -> None:
    """Zeroing column 8 (QRS offset) forces `:266-268` -- the arm carrying the misplaced
    parenthesis -- to be taken. Prove the arm is reached and the function still delineates.
    """
    sig, fs = real_ecg("ludb__data_1")
    fpt = _delineated(sig[:, 0], fs)
    fpt[:, 7] = 0.0  # column 8 (0-based 7): QRS offset -> S-wave L-point arm
    assert np.all(fpt[:, 6] != 0), "the S peak (column 7) must stay non-zero to reach the arm"
    out = Check_T_Wave(sig[:, 0], fs, fpt)
    assert np.count_nonzero(out[:, 8]) > 0, "the L-point column was not populated"


# --------------------------------------------------------------------------------------
# Tripwire -- keep Dx 1-D.
# --------------------------------------------------------------------------------------


def test_dx_is_one_dimensional() -> None:
    """Unlike ``T_Detection``, ``Check_T_Wave`` keeps only wavelet level x -- a 1-D ``Dx``."""
    sig, fs = real_ecg("ludb__data_1")
    x = sig[:, 0]
    dx = CTW._wavelet(CTW._prefilter(x, fs, _delineated(x, fs)), fs)
    assert dx.ndim == 1
