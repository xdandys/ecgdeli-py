"""Throws replicated from MATLAB.

Several registered ECGdeli defects manifest as *errors*, not as wrong numbers. Under D1
those throws are part of the specification: the port must fail in the same place, for the
same reason. ``tools/matlab/gen_crash_goldens.m`` captured the exact ``MException`` for
each one -- identifier, message, stack -- and committed it to ``tests/goldens/crash/``.

Until Stage 3 nothing asserted those identifiers, so the crash goldens were documentation
rather than a gate. :class:`MatlabError` carries the identifier, which lets a test say

    with pytest.raises(MatlabIndexError) as exc:
        Sync_R_Peaks([], fs)
    assert exc.value.identifier == str(golden("crash/B3_sync_r_peaks_empty")["identifier"])

-- i.e. assert that the port raised *for MATLAB's reason*, not merely that something blew
up. "Something blew up" is satisfied by a typo.

The subclasses also inherit the natural Python exception, so a caller who only wants to
know that the index was bad still writes ``except IndexError``. That is the whole reason
for the multiple inheritance: the identifier is there for the parity gate, and the Python
type is there for everyone else.
"""

from __future__ import annotations

__all__ = ["MatlabError", "MatlabIndexError", "MatlabUndefinedError", "MatlabValueError"]


class MatlabError(Exception):
    """A throw replicated from MATLAB, carrying its ``MException`` identifier.

    Args:
        identifier: the MATLAB identifier, e.g. ``"MATLAB:badsubscript"``. This is the
            field the crash goldens pin, so it is what the parity tests compare.
        message: MATLAB's message text, reproduced verbatim where it is known.
    """

    def __init__(self, identifier: str, message: str) -> None:
        self.identifier = identifier
        self.matlab_message = message
        super().__init__(f"{identifier}: {message}")


class MatlabIndexError(MatlabError, IndexError):
    """``MATLAB:badsubscript`` -- an index ran past the end of an array.

    B3 (``Sync_R_Peaks.m:123``) and B15 (``T_Detection.m:478``) both land here.
    """


class MatlabUndefinedError(MatlabError, NameError):
    """``MATLAB:UndefinedFunction`` -- a variable or function was never defined.

    B7 (``QRS_Detection.m:156``, ``rms_Dx_base`` never preallocated) and B1
    (``Sync_Channels.m:143``, ``Sync_Class`` does not exist) both land here.
    """


class MatlabValueError(MatlabError, ValueError):
    """A hand-written ``error('...')`` -- an argument the function rejected on purpose.

    ``Annotate_ECG_Multi.m:81``, ``:83``, ``:86`` and ``:91`` are the four in scope. They
    call the one-argument form of ``error``, which produces an ``MException`` with an
    **empty identifier** -- measured, and pinned in ``stage5/annotate_errors``. So these
    raise with ``identifier == ""``, and the message text is the only thing that
    distinguishes them. That is MATLAB's choice, not ours, and the tests assert the message.
    """
