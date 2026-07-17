"""Stage 5: ``Annotate_ECG_Multi``'s dispatch, and ``Sync_Channels``, which cannot run.

End-to-end ``'QRS'`` parity lives in ``test_regression.py`` (the R0 oracle). This file covers
the entry point's *edges* -- the flag whitelist, the varargin dispatch, the four hand-written
``error()`` calls and the two ways their validation is broken (B36) -- and the one function in
the toolbox that has never been able to execute (B1). The realistic 12-lead signal comes from a
committed oracle record; every assertion is on behaviour (a raised exception with its measured
message, a filled column block, a structural invariant), not a frozen FPT.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from ecgdeli._errors import MatlabIndexError, MatlabUndefinedError, MatlabValueError
from ecgdeli._matlab.processing import Annotate_ECG_Multi, Sync_Channels
from ecgdeli.compat import F64
from tests._synth import real_ecg

SIGNAL, FS = real_ecg("ludb__data_1")  # a clean 12-lead LUDB record at 500 Hz

#: A well-formed supplied FPT: the first four R peaks the QRS pass finds on this record.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    _R = Annotate_ECG_Multi(SIGNAL, FS, "QRS")[0][:4, 5]
GOOD_FPT: F64 = np.zeros((4, 13))
GOOD_FPT[:, 5] = _R


def _annotate(*args: object) -> tuple[F64, list[F64]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return Annotate_ECG_Multi(SIGNAL, FS, *args)


# ------------------------------------------------------------------- the flag whitelist


@pytest.mark.parametrize("flag", ["all", "PQRST", "PQRS", "P", "PT"])
def test_the_p_flags_run(flag: str) -> None:
    """All eight flags dispatch. ``'all'`` is the default, so until Stage 8 wired ``P_Detection``
    a bare ``Annotate_ECG_Multi(signal, fs)`` raised. This asserts only that the dispatch runs
    and fills the P columns; the values are gated against the oracle in ``test_regression.py``.
    """
    mc, _cell = _annotate(flag)
    assert mc.shape[1] == 13
    assert np.count_nonzero(mc[:, 0:3]) > 0, "the P columns are empty -- P_Detection did not run"


@pytest.mark.parametrize("flag", ["QRST", "T"])
def test_the_t_flags_run(flag: str) -> None:
    """The T dispatch runs ``T_Detection`` per lead then re-syncs; here we assert only that it
    stopped raising and filled the T columns.
    """
    mc, _cell = _annotate(flag)
    assert mc.shape[1] == 13
    assert np.count_nonzero(mc[:, 8:12]) > 0, "the T columns are empty -- T_Detection did not run"


def test_the_default_flag_is_all_and_delineates_everything() -> None:
    """No varargin means ``'all'``, not ``'QRS'`` -- the toolbox's default entry point."""
    mc, _cell = _annotate()
    assert np.count_nonzero(mc[:, 0:3]) > 0, "no P wave"
    assert np.count_nonzero(mc[:, 3:8]) > 0, "no QRS"
    assert np.count_nonzero(mc[:, 8:12]) > 0, "no T wave"


def test_unknown_flag_raises_matlabs_error() -> None:
    """MATLAB throws with an **empty identifier** (a one-arg ``error()``)."""
    with pytest.raises(MatlabValueError) as exc:
        _annotate("QRSX")
    assert exc.value.identifier == ""
    assert exc.value.matlab_message == "ECG waves to detect not recognized"


def test_flags_are_case_sensitive() -> None:
    """``strcmp``, not ``strcmpi``. 'qrs' is not a flag."""
    with pytest.raises(MatlabValueError):
        _annotate("qrs")


# --------------------------------------------------------------- the varargin dispatch


def test_more_than_two_optional_arguments_raises() -> None:
    """``:86`` -- 'Number of optional must not be more than 2'."""
    with pytest.raises(MatlabValueError) as exc:
        _annotate("QRS", GOOD_FPT, "extra")
    assert exc.value.matlab_message == "Number of optional must not be more than 2"


def test_a_supplied_fpt_narrower_than_13_columns_raises() -> None:
    """``:81``, and only when the table has at least one row -- see B36 below."""
    with pytest.raises(MatlabValueError) as exc:
        _annotate("QRS", np.zeros((3, 5)))
    assert exc.value.matlab_message == "FPT table does not have the correct size"


def test_a_supplied_fpt_with_a_zero_r_peak_raises() -> None:
    """``:83``. The ``0`` in column 6 is the "not detected" sentinel -- exactly what an FPT
    round-tripped through a QRS-only ``annotate`` carries in *other* columns. Here it is
    rejected, loudly, which is the right call and a rare one.
    """
    bad = GOOD_FPT.copy()
    bad[1, 5] = 0
    with pytest.raises(MatlabValueError) as exc:
        _annotate("QRS", bad)
    assert exc.value.matlab_message == "R peak positions in the FPT are not correct"


def test_b36_a_zero_row_narrow_fpt_dies_on_the_wrong_line() -> None:
    """B36, direction 1. ``:80``'s ``&&`` lets an empty table past the size check.

    ``if size(FPT,2) < 13 && size(FPT,1) >= 1`` -- so a table with **zero rows** never trips
    the size error, however narrow it is. A 0x3 table falls through to ``:82``'s ``FPT(:,6)``
    and dies with ``MATLAB:badsubscript`` instead of the message written for it one line above.
    """
    with pytest.raises(MatlabIndexError) as exc:
        _annotate("QRS", np.zeros((0, 3)))
    assert exc.value.identifier == "MATLAB:badsubscript"


def test_b36_a_zero_row_wide_fpt_validates_vacuously() -> None:
    """B36, direction 2. ``all([])`` is **true**, so an empty 13-column FPT sails through:
    ``~all(FPT(:,6) > 0)`` is false for a 0-row table, so validation passes and the pipeline
    runs with an FPT that has no beats. Replicated, not guarded -- a guard would put the port
    out of parity on an input a user can trivially produce (``QRS_Detection`` returns ``[]`` on
    a flat lead, and feeding that back in is an obvious thing to do).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        mc, cells = Annotate_ECG_Multi(SIGNAL, FS, "QRS", np.zeros((0, 13)))
    assert mc.shape == (0, 13)
    assert all(c.shape[0] == 0 for c in cells)


# ------------------------------------------------------------------ the fpt_flag path


def test_a_supplied_fpt_routes_through_check_r_peaks_multi() -> None:
    """A supplied FPT changes two things: every lead goes through ``Check_R_Peaks_Multi``
    instead of ``QRS_Detection``, and the first ``Sync_Beats`` is skipped -- so the ``'QRS'``
    path with a supplied FPT syncs once, not twice. It runs and preserves the beat count.
    """
    mc, cells = _annotate("QRS", GOOD_FPT)
    assert mc.shape[1] == 13
    assert len(cells) == SIGNAL.shape[1]
    assert mc.shape[0] == GOOD_FPT.shape[0], "the supplied beats survive the single sync"


def test_a_single_lead_signal_takes_the_single_channel_return() -> None:
    """One lead, and the whole cross-channel cleaning cascade is skipped -- a single cell out."""
    mc, cells = Annotate_ECG_Multi(SIGNAL[:, 0], FS, "QRS")
    assert mc.shape[1] == 13
    assert len(cells) == 1


def test_a_row_vector_is_transposed() -> None:
    """A 1xN signal is one lead, not N leads -- the same answer as the column."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        col_mc, _col_cells = Annotate_ECG_Multi(SIGNAL[:, 0], FS, "QRS")
        row_mc, row_cells = Annotate_ECG_Multi(SIGNAL[:, 0].copy().reshape(1, -1), FS, "QRS")
    np.testing.assert_array_equal(row_mc, col_mc)
    assert len(row_cells) == 1


# ================================================= Sync_Channels -- B1, and B2 is dead


def _channels(n_channels: int, base: tuple[int, ...] = (1000, 1800, 2600, 3400)) -> list[F64]:
    cells = [np.zeros((len(base), 13)) for _ in range(n_channels)]
    for i, c in enumerate(cells):
        c[:, 5] = np.array(base, dtype=float) + 5 * i
    return cells


def test_sync_channels_throws_where_matlab_throws() -> None:
    """B1. ``Sync_Class`` does not exist and never has -- not a file, subfunction, or git
    object. So ``Sync_Channels`` throws at ``:143`` the moment any beat clears the vote, which
    for any multi-channel input with any agreement is immediately.
    """
    with pytest.raises(MatlabUndefinedError) as exc:
        Sync_Channels(_channels(3), 1000.0)
    assert exc.value.identifier == "MATLAB:UndefinedFunction"
    assert "Sync_Class" in exc.value.matlab_message


def test_sync_channels_single_channel_return_works() -> None:
    """One of the two exits that *do* return -- reached before ``Sync_Class`` can be called.
    A single channel comes back verbatim (the 100 ms RR survives, as in ``Sync_Beats``).
    """
    one = np.zeros((5, 13))
    one[:, 5] = [1000, 1100, 1900, 2700, 3500]
    got, got_cells = Sync_Channels([one], 1000.0)
    np.testing.assert_array_equal(got, one)
    np.testing.assert_array_equal(got_cells[0], one)


def test_sync_channels_empty_vote_returns_before_it_can_throw() -> None:
    """The other returning exit. ``:143`` sits inside ``if V >= Voting_Threshhold``; if nothing
    is ever accepted, ``M`` stays empty, ``:161``'s guard fires, and the function returns
    ``[]`` without reaching ``Sync_Class``. Five channels, one beat, four empty: ``V = 0.2``.
    """
    one = np.zeros((1, 13))
    one[0, 5] = 1000
    cells = [one, *[np.zeros((0, 13)) for _ in range(4)]]
    got, got_cells = Sync_Channels(cells, 1000.0)
    assert got.shape[0] == 0
    assert all(c.shape[0] == 0 for c in got_cells)


def test_b2_is_dead_code() -> None:
    """B2 is not an open bug -- it is unreachable, and the exits prove it.

    ``sort(M(:,3))`` at ``:169`` (sorting by P-offset where the R peak was meant, the
    permutation then never applied) can never execute: ``Sync_Channels`` has exactly three
    exits, all above ``:169`` -- single channel returns, no beat accepted returns empty, any
    beat accepted throws. There is no fourth, so ``:167-179`` is dead. This enumerates the
    exits rather than asserting a line is never hit, because that is the actual claim.
    """
    one = np.zeros((3, 13))
    one[:, 5] = [1000, 1800, 2600]
    synced, _ = Sync_Channels([one], 1000.0)  # exit 1: single channel
    assert synced.shape[0] == 3

    lone = np.zeros((1, 13))
    lone[0, 5] = 1000
    synced, _ = Sync_Channels([lone, *[np.zeros((0, 13)) for _ in range(4)]], 1000.0)
    assert synced.shape[0] == 0  # exit 2: nothing accepted

    for n_channels in (2, 3, 5, 12):  # exit 3: anything accepted -> throws
        with pytest.raises(MatlabUndefinedError):
            Sync_Channels(_channels(n_channels, (1000, 1800, 2600, 3400)), 1000.0)


def test_sync_channels_has_no_fixed_mode_fix() -> None:
    """And it gets none, deliberately. What a "synced class" *is* cannot be recovered -- no
    sibling computes one, no caller consumes one, column 13 is 0 everywhere -- so ``fixed``
    throws exactly as ``matlab`` does, and this test stops anyone inventing a specification.
    """
    from ecgdeli import fidelity

    for mode in ("matlab", "fixed"):
        with fidelity(mode), pytest.raises(MatlabUndefinedError):
            Sync_Channels(_channels(3), 1000.0)
