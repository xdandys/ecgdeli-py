"""Shared test fixtures, tolerances, and FPT comparison helpers.

Tolerances come straight from docs/DESIGN.md (fidelity policy):

* integer sample indices (every FPT column): **exact equality**
* float signals and intermediates: ``rtol=1e-9, atol=1e-12``

Any path that cannot hit these documents why in ``docs/PARITY.md``.
"""

from __future__ import annotations

import os
import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ecgdeli.fpt import FPT_COLUMNS

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DIR = REPO_ROOT / "tests" / "goldens"

#: Machine-checked facts (bug statuses, coverage notes) that tests look up instead of grepping
#: ``docs/PARITY.md`` prose.
REGISTER_PATH = REPO_ROOT / "tests" / "register.toml"

#: Tier-2/Tier-3 goldens are gitignored and generated locally.
GOLDEN_FULL_DIR = Path(os.environ.get("ECGDELI_GOLDEN_ROOT", GOLDEN_DIR / "full"))

RTOL = 1e-9
ATOL = 1e-12

#: The FPT column layout lives in :mod:`ecgdeli.fpt` -- the package owns it, and the tests
#: import it rather than keeping a second copy that could drift.
__all__ = ["ATOL", "FPT_COLUMNS", "GOLDEN_DIR", "GOLDEN_FULL_DIR", "RTOL", "register"]


@lru_cache(maxsize=1)
def register() -> dict[str, Any]:
    """The fact fixture (``tests/register.toml``): bug statuses + coverage notes."""
    with REGISTER_PATH.open("rb") as fh:
        return tomllib.load(fh)


def _load(path: Path) -> dict[str, npt.NDArray[Any]]:
    with np.load(path, allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


def assert_close(actual: npt.ArrayLike, expected: npt.ArrayLike, *, what: str = "signal") -> None:
    """Compare float signals at the project tolerance."""
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float64),
        np.asarray(expected, dtype=np.float64),
        rtol=RTOL,
        atol=ATOL,
        err_msg=what,
    )


def assert_fpt_equal(actual: npt.ArrayLike, expected: npt.ArrayLike) -> None:
    """Compare two raw 1-based N x 13 FPT tables.

    Sample indices must match **exactly** -- a 1e-9 tolerance on an integer
    index is meaningless, and the whole point of the parity gate is that a
    one-sample shift is a failure.

    The two sentinels are compared as sentinels, not as numbers:

    * ``0``   -- not detected / stage not run
    * ``NaN`` -- detection failed for this beat

    ``assert_allclose`` would happily let a ``0`` masquerade as a near-zero
    float, and ``NaN != NaN`` under plain ``==``. Both are checked structurally.
    """
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)

    assert a.shape == e.shape, f"FPT shape {a.shape} != golden {e.shape} (beat count differs)"
    if a.size == 0:
        return

    a_nan, e_nan = np.isnan(a), np.isnan(e)
    if not np.array_equal(a_nan, e_nan):
        rows, cols = np.nonzero(a_nan != e_nan)
        col = FPT_COLUMNS[cols[0]] if cols[0] < len(FPT_COLUMNS) else f"col{cols[0]}"
        raise AssertionError(
            f"NaN sentinel mismatch at beat {rows[0]}, column {col}: "
            f"got {a[rows[0], cols[0]]!r}, golden {e[rows[0], cols[0]]!r}"
        )

    a_z, e_z = (a == 0) & ~a_nan, (e == 0) & ~e_nan
    if not np.array_equal(a_z, e_z):
        rows, cols = np.nonzero(a_z != e_z)
        col = FPT_COLUMNS[cols[0]] if cols[0] < len(FPT_COLUMNS) else f"col{cols[0]}"
        raise AssertionError(
            f"zero ('not detected') sentinel mismatch at beat {rows[0]}, column {col}: "
            f"got {a[rows[0], cols[0]]!r}, golden {e[rows[0], cols[0]]!r}"
        )

    valid = ~a_nan
    if not np.array_equal(a[valid], e[valid]):
        bad = np.nonzero(a != e)
        r, c = int(bad[0][0]), int(bad[1][0])
        col = FPT_COLUMNS[c] if c < len(FPT_COLUMNS) else f"col{c}"
        raise AssertionError(
            f"{len(bad[0])} FPT cell(s) differ; first at beat {r}, column {col}: "
            f"got {a[r, c]!r}, golden {e[r, c]!r}"
        )
