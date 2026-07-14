"""Stage 5: ``Annotate_ECG_Multi``'s dispatch, and ``Sync_Channels``, which cannot run.

The end-to-end ``'QRS'`` parity gate lives in ``test_sync_beats.py``. This file covers the
entry point's *edges* -- the flag whitelist, the varargin dispatch, the four hand-written
``error()`` calls and the two ways their validation is broken (B36) -- and the one function
in the toolbox that has never been able to execute (B1).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from ecgdeli._errors import MatlabIndexError, MatlabUndefinedError, MatlabValueError
from ecgdeli._matlab.processing import Annotate_ECG_Multi, Sync_Channels
from ecgdeli.compat import F64
from tests.conftest import GOLDEN_DIR, assert_fpt_equal

STAGE5 = GOLDEN_DIR / "stage5"
Golden = dict[str, npt.NDArray[Any]]


def _load(path: Path) -> Golden:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _table(g: Golden, key: str) -> F64:
    arr = np.asarray(g[key], dtype=np.float64)
    return arr.reshape(0, 13) if arr.size == 0 else arr


def _text(g: Golden, key: str) -> str:
    arr = np.asarray(g[key]).ravel()
    return "" if arr.size == 0 else str(arr[0])


def _threw(g: Golden, case: str) -> bool:
    return bool(np.asarray(g[f"{case}__threw"]).ravel()[0])


ERRORS = _load(STAGE5 / "annotate_errors.npz")
CHANNELS = _load(STAGE5 / "sync_channels.npz")

# The signal `annotate_errors` was measured on. It does not ship it -- it is byte-for-byte
# the one `annotate_qrs__example10s` already carries, and a committed golden should not pay
# for the same 935 KB float64 array twice. `signal_from` names it, and
# `test_the_error_goldens_point_at_a_real_signal` asserts the link rather than trusting it.
_EXAMPLE = _load(STAGE5 / "annotate_qrs__example10s.npz")
SIGNAL: F64 = np.asarray(_EXAMPLE["signal"], dtype=np.float64)
FS = float(np.asarray(_EXAMPLE["fs"]).ravel()[0])

#: A well-formed supplied FPT: the first four R peaks of the example's own FPT_MultiChannel.
GOOD_FPT: F64 = np.zeros((4, 13))
GOOD_FPT[:, 5] = [457, 1040, 1622, 2200]


def _annotate(*args: object) -> tuple[F64, list[F64]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return Annotate_ECG_Multi(SIGNAL, FS, *args)


def test_the_error_goldens_point_at_a_real_signal() -> None:
    """E11's rule, kept without paying for it twice: ``y == f(x)`` for the ``x`` we ship.

    ``annotate_errors`` names its input rather than duplicating it. If that name ever stops
    resolving, every assertion in this file is measuring MATLAB's answer to a *different*
    question -- which is precisely the failure mode E11 exists to prevent.
    """
    named = _text(ERRORS, "signal_from")
    assert named == "stage5/annotate_qrs__example10s"
    assert (GOLDEN_DIR / f"{named}.npz").exists()
    assert float(np.asarray(ERRORS["fs"]).ravel()[0]) == FS
    assert SIGNAL.shape == (10000, 12)


# ------------------------------------------------------------------- the flag whitelist


@pytest.mark.parametrize("flag", ["all", "PQRST", "PQRS", "P", "PT"])
def test_the_p_flags_now_run(flag: str) -> None:
    """Stage 8's wiring: `:132-133` runs ``P_Detection`` per lead. **All eight flags now work.**

    These five raised ``NotImplementedError`` for eight stages. `:133` is the line that
    retires it, and with it the last hole in the toolbox's entry point -- ``'all'`` is the
    **default** flag, so until this stage a user calling ``Annotate_ECG_Multi(signal, fs)``
    got an exception.

    This asserts only that the dispatch runs and fills the P columns; the values are gated
    against MATLAB in ``test_p_detection.py``.
    """
    mc, _cell = _annotate(flag)
    assert mc.shape[1] == 13
    assert np.count_nonzero(mc[:, 0:3]) > 0, "the P columns are empty -- P_Detection did not run"


@pytest.mark.parametrize("flag", ["QRST", "T"])
def test_the_t_flags_now_run(flag: str) -> None:
    """Stage 7's wiring: `:127-128` runs ``T_Detection`` per lead, then `:138` re-syncs.

    This asserts only that the dispatch stopped raising -- the values are gated against
    MATLAB elsewhere. It exists so the guard above cannot quietly go on "covering" a flag
    that in fact works.
    """
    mc, _cell = _annotate(flag)
    assert mc.shape[1] == 13
    assert np.count_nonzero(mc[:, 9:12]) > 0, "the T columns are empty -- T_Detection did not run"


def test_the_default_flag_is_all_and_now_delineates_everything() -> None:
    """``:71``. No varargin means ``'all'``, not ``'QRS'``. Do not let it quietly do less.

    The toolbox's **default entry point**, gated end to end for the first time in the project.
    """
    mc, _cell = _annotate()
    assert np.count_nonzero(mc[:, 0:3]) > 0, "no P wave"
    assert np.count_nonzero(mc[:, 3:8]) > 0, "no QRS"
    assert np.count_nonzero(mc[:, 8:12]) > 0, "no T wave"


def test_unknown_flag_raises_matlabs_error() -> None:
    """``:91``. Measured: MATLAB throws with an **empty identifier** (a one-arg ``error()``)."""
    assert _threw(ERRORS, "unknown_flag")
    with pytest.raises(MatlabValueError) as exc:
        _annotate("QRSX")
    assert exc.value.identifier == _text(ERRORS, "unknown_flag__identifier") == ""
    assert exc.value.matlab_message == _text(ERRORS, "unknown_flag__message")
    assert exc.value.matlab_message == "ECG waves to detect not recognized"


def test_flags_are_case_sensitive() -> None:
    """``strcmp``, not ``strcmpi``. 'qrs' is not a flag."""
    with pytest.raises(MatlabValueError):
        _annotate("qrs")


# --------------------------------------------------------------- the varargin dispatch


def test_more_than_two_optional_arguments_raises() -> None:
    """``:86``, missing word and all -- 'Number of optional must not be more than 2'."""
    assert _threw(ERRORS, "too_many_varargin")
    with pytest.raises(MatlabValueError) as exc:
        _annotate("QRS", GOOD_FPT, "extra")
    assert exc.value.matlab_message == _text(ERRORS, "too_many_varargin__message")
    assert exc.value.matlab_message == "Number of optional must not be more than 2"


def test_a_supplied_fpt_narrower_than_13_columns_raises() -> None:
    """``:81``, and only when the table has at least one row -- see B36 below."""
    assert _threw(ERRORS, "fpt_too_narrow")
    with pytest.raises(MatlabValueError) as exc:
        _annotate("QRS", np.zeros((3, 5)))
    assert exc.value.matlab_message == _text(ERRORS, "fpt_too_narrow__message")
    assert exc.value.matlab_message == "FPT table does not have the correct size"


def test_a_supplied_fpt_with_a_zero_r_peak_raises() -> None:
    """``:83``. The ``0`` in column 6 is the "not detected" sentinel (§4.1) -- and it is
    exactly what an FPT round-tripped through a QRS-only ``annotate`` carries in *other*
    columns. Here it is rejected, loudly, which is the right call and a rare one."""
    assert _threw(ERRORS, "fpt_r_not_positive")
    bad = GOOD_FPT.copy()
    bad[1, 5] = 0
    with pytest.raises(MatlabValueError) as exc:
        _annotate("QRS", bad)
    assert exc.value.matlab_message == _text(ERRORS, "fpt_r_not_positive__message")
    assert exc.value.matlab_message == "R peak positions in the FPT are not correct"


def test_b36_a_zero_row_narrow_fpt_dies_on_the_wrong_line() -> None:
    """B36, direction 1. ``:80``'s ``&&`` lets an empty table past the size check.

    ``if size(FPT,2) < 13 && size(FPT,1) >= 1`` -- so a table with **zero rows** never trips
    the size error, however narrow it is. A 0x3 table falls straight through to ``:82``'s
    ``FPT(:,6)`` and dies with ``MATLAB:badsubscript`` instead of the perfectly good message
    written for it one line above.

    Measured, not inferred: MATLAB throws ``MATLAB:badsubscript`` at ``Annotate_ECG_Multi:82``.
    """
    assert _threw(ERRORS, "fpt_zero_rows_narrow")
    assert _text(ERRORS, "fpt_zero_rows_narrow__identifier") == "MATLAB:badsubscript"
    assert int(np.asarray(ERRORS["fpt_zero_rows_narrow__stack_line"]).ravel()[0]) == 82

    with pytest.raises(MatlabIndexError) as exc:
        _annotate("QRS", np.zeros((0, 3)))
    assert exc.value.identifier == "MATLAB:badsubscript"


def test_b36_a_zero_row_wide_fpt_validates_vacuously() -> None:
    """B36, direction 2. ``all([])`` is **true**, so an empty 13-column FPT sails through.

    ``:82``'s ``~all(FPT(:,6) > 0)`` is ``~true`` for a 0-row table -- i.e. false -- so
    validation *passes* and the pipeline runs with an FPT that has no beats in it. Measured:
    it does not throw.

    Replicated, not guarded. A guard here would be a fix, and it would put the port out of
    parity on an input a user can trivially produce: ``QRS_Detection`` returns ``[]`` on a
    flat lead, and feeding that back in is an obvious thing to do.
    """
    assert not _threw(ERRORS, "fpt_zero_rows_wide")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        mc, cells = Annotate_ECG_Multi(SIGNAL, FS, "QRS", np.zeros((0, 13)))

    assert_fpt_equal(mc, _table(ERRORS, "fpt_zero_rows_wide__FPT_MultiChannel"))
    for k, got in enumerate(cells, start=1):
        assert_fpt_equal(got, _table(ERRORS, f"fpt_zero_rows_wide__FPT_Cell_{k:02d}"))


# ------------------------------------------------------------------ the fpt_flag path


def test_a_supplied_fpt_routes_through_check_r_peaks_multi() -> None:
    """``:98-100`` and ``:116``. A supplied FPT changes **two** things, not one.

    Every lead goes through ``Check_R_Peaks_Multi`` instead of ``QRS_Detection`` -- and the
    first ``Sync_Beats`` (``:117``) is **skipped entirely**, because ``elseif ~fpt_flag``.
    So the ``'QRS'`` path with a supplied FPT syncs *once*, not twice.
    """
    assert not _threw(ERRORS, "supplied_fpt")
    got_mc, got_cells = _annotate("QRS", GOOD_FPT)

    assert_fpt_equal(got_mc, _table(ERRORS, "supplied_fpt__FPT_MultiChannel"))
    for k, got in enumerate(got_cells, start=1):
        assert_fpt_equal(got, _table(ERRORS, f"supplied_fpt__FPT_Cell_{k:02d}"))


def test_a_single_lead_signal_takes_sync_beats_single_channel_return() -> None:
    """D10 through the public entry point: one lead, and the whole cleaning cascade is skipped."""
    assert not _threw(ERRORS, "single_lead")
    got_mc, got_cells = Annotate_ECG_Multi(SIGNAL[:, 0], FS, "QRS")

    assert_fpt_equal(got_mc, _table(ERRORS, "single_lead__FPT_MultiChannel"))
    assert len(got_cells) == 1
    assert_fpt_equal(got_cells[0], _table(ERRORS, "single_lead__FPT_Cell_01"))


def test_a_row_vector_is_transposed() -> None:
    """``:53-57``. A 1xN signal is one lead, not N leads. Same answer as the column."""
    assert not _threw(ERRORS, "row_vector")
    got_mc, got_cells = Annotate_ECG_Multi(SIGNAL[:, 0].copy().reshape(1, -1), FS, "QRS")

    assert_fpt_equal(got_mc, _table(ERRORS, "row_vector__FPT_MultiChannel"))
    assert_fpt_equal(got_mc, _table(ERRORS, "single_lead__FPT_MultiChannel"))
    assert len(got_cells) == 1


# ================================================= Sync_Channels -- B1, and B2 is dead


def test_sync_channels_throws_where_matlab_throws() -> None:
    """B1. ``Sync_Class`` does not exist, and never has.

    Not as a file, not as a subfunction, not in any subdirectory, not in git history --
    ``git log -S "Sync_Class"`` returns exactly one commit, the initial import, which added
    the *call* and no definition. So the function throws at ``:143`` the moment any beat
    clears the vote, which for any multi-channel input with any agreement at all is
    immediately.

    Asserted against MATLAB's own identifier, message **and stack line** -- not merely that
    something blew up. "Something blew up" is satisfied by a typo.
    """
    assert _threw(CHANNELS, "sync_class_throw")
    assert _text(CHANNELS, "sync_class_throw__identifier") == "MATLAB:UndefinedFunction"
    assert int(np.asarray(CHANNELS["sync_class_throw__stack_line"]).ravel()[0]) == 143

    cells = [np.zeros((4, 13)) for _ in range(3)]
    for i, c in enumerate(cells):
        c[:, 5] = np.array([1000, 1800, 2600, 3400]) + 5 * i

    with pytest.raises(MatlabUndefinedError) as exc:
        Sync_Channels(cells, 1000.0)

    assert exc.value.identifier == _text(CHANNELS, "sync_class_throw__identifier")
    assert exc.value.matlab_message == _text(CHANNELS, "sync_class_throw__message")
    assert "Sync_Class" in exc.value.matlab_message


def test_sync_channels_single_channel_return_works() -> None:
    """One of the two exits that *do* return -- reached before ``Sync_Class`` can be called.

    Worth banking, and worth banking **now**: after 2026-08-03 no MATLAB exists to say what
    this does, and "the function is unvalidatable" would have been the whole story when in
    fact two of its three exits are perfectly checkable.
    """
    assert not _threw(CHANNELS, "single_channel")
    one = np.zeros((5, 13))
    one[:, 5] = [1000, 1100, 1900, 2700, 3500]

    got, got_cells = Sync_Channels([one], 1000.0)
    assert_fpt_equal(got, _table(CHANNELS, "single_channel__FPT_Synced"))
    assert_fpt_equal(got_cells[0], _table(CHANNELS, "single_channel__FPT_Cell_Synced_01"))
    assert_fpt_equal(got, one)  # verbatim -- the 100 ms RR survives, as in Sync_Beats


def test_sync_channels_empty_vote_returns_before_it_can_throw() -> None:
    """The other returning exit. ``:143`` sits *inside* ``if V >= Voting_Threshhold``.

    If nothing is ever accepted, ``M`` stays empty, ``:161``'s guard fires, and the function
    returns ``[]`` -- without ever reaching ``Sync_Class``. Five channels, one beat, four
    empty tables: ``V = 0.2``.
    """
    assert not _threw(CHANNELS, "no_beat_accepted")
    one = np.zeros((1, 13))
    one[0, 5] = 1000
    cells = [one, *[np.zeros((0, 13)) for _ in range(4)]]

    got, got_cells = Sync_Channels(cells, 1000.0)
    assert got.shape[0] == 0
    assert all(c.shape[0] == 0 for c in got_cells)
    assert_fpt_equal(got, _table(CHANNELS, "no_beat_accepted__FPT_Synced"))


def test_b2_is_dead_code() -> None:
    """★ E26. B2 is not an open bug. It is **unreachable**, and the exits prove it.

    The register carries B2 -- ``sort(M(:,3))`` at ``:169``, sorting by P-offset where the R
    peak was meant, with the permutation then never applied to ``FPT_Synced`` -- as ``open``.
    It cannot be. ``Sync_Channels`` has exactly three exits:

    * ``N_Channels == 1``          -> returns at ``:51-56``, **above** ``:169``;
    * no beat clears the vote      -> returns at ``:161-165``, **above** ``:169``;
    * any beat clears the vote     -> **throws** at ``:143``, **above** ``:169``.

    There is no fourth. So ``:167-179`` can never execute, no golden for it exists, and none
    can ever be made -- not before the licence expires, not after, not ever. B2 joins B14 and
    B24 as ``dead``.

    This test enumerates the exits rather than asserting a line is never hit, because that is
    the actual claim: *every* multi-channel input either throws or returns empty.
    """
    # Exit 1: single channel.
    one = np.zeros((3, 13))
    one[:, 5] = [1000, 1800, 2600]
    synced, _ = Sync_Channels([one], 1000.0)
    assert synced.shape[0] == 3

    # Exit 2: multi-channel, nothing accepted -> empty, no throw.
    lone = np.zeros((1, 13))
    lone[0, 5] = 1000
    synced, _ = Sync_Channels([lone, *[np.zeros((0, 13)) for _ in range(4)]], 1000.0)
    assert synced.shape[0] == 0

    # Exit 3: multi-channel, anything accepted -> throws. There is no way past this.
    for n_channels in (2, 3, 5, 12):
        cells = [np.zeros((4, 13)) for _ in range(n_channels)]
        for i, c in enumerate(cells):
            c[:, 5] = np.array([1000, 1800, 2600, 3400]) + 3 * i
        with pytest.raises(MatlabUndefinedError):
            Sync_Channels(cells, 1000.0)


def test_sync_channels_has_no_fixed_mode_fix() -> None:
    """And it gets none, deliberately -- the third such entry (cf. B29, B32).

    What a "synced class" *is* cannot be recovered: no sibling computes one, no comment
    describes one, no caller consumes one, and column 13 is 0 everywhere in the pipeline. A
    majority vote, a mode, a max -- each is a guess, and each would put the port's only
    unvalidatable branch behind a flag whose entire purpose is to be *better*, not merely
    different.

    So ``fixed`` throws exactly as ``matlab`` does, and this test exists so that nobody
    later "completes" the function and quietly invents a specification for it.
    """
    from ecgdeli import fidelity

    cells = [np.zeros((4, 13)) for _ in range(3)]
    for i, c in enumerate(cells):
        c[:, 5] = np.array([1000, 1800, 2600, 3400]) + 5 * i

    for mode in ("matlab", "fixed"):
        with fidelity(mode), pytest.raises(MatlabUndefinedError):
            Sync_Channels(cells, 1000.0)
