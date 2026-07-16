"""Throws replicated from MATLAB.

Several ECGdeli defects manifest as *errors*, not as wrong numbers. The port must fail in
the same place, for the same reason. :class:`MatlabError` carries MATLAB's ``MException``
identifier, which lets a test assert the port raised *for MATLAB's reason*, not merely that
something blew up.

Each subclass uses **multiple inheritance**: it carries the MATLAB identifier for the parity
gate, and it also inherits the natural Python exception type, so a caller who only wants to
know that the index was bad still writes ``except IndexError``.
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
    """``MATLAB:badsubscript`` -- an index ran past the end of an array (B3, B15)."""


class MatlabUndefinedError(MatlabError, NameError):
    """``MATLAB:UndefinedFunction`` -- a variable or function was never defined (B1, B7)."""


class MatlabValueError(MatlabError, ValueError):
    """A hand-written ``error('...')`` -- an argument the function rejected on purpose.

    The four ``Annotate_ECG_Multi`` throws in scope call the one-argument form of ``error``,
    which produces an ``MException`` with an **empty identifier**. So these raise with
    ``identifier == ""``, and the message text is the only thing that distinguishes them.
    """
