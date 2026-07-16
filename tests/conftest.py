"""Shared test fixtures, tolerances, and FPT comparison helpers.

Tolerances come straight from DESIGN.md (fidelity policy):

* integer sample indices (every FPT column): **exact equality**
* float signals and intermediates: ``rtol=1e-9, atol=1e-12``

Any stage that cannot hit these must document why in ``porting/PARITY.md``
*before* moving on.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from ecgdeli.fpt import FPT_COLUMNS

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DIR = REPO_ROOT / "tests" / "goldens"

#: Machine-checked facts (bug statuses, coverage/Gate-C notes) that tests used to grep out of
#: ``porting/PARITY.md`` prose. Migrated to a fixture in R2 so the prose can be compressed.
REGISTER_PATH = REPO_ROOT / "tests" / "register.toml"

#: Tier-2/Tier-3 goldens are gitignored and generated locally (§6.3).
GOLDEN_FULL_DIR = Path(os.environ.get("ECGDELI_GOLDEN_ROOT", GOLDEN_DIR / "full"))

RTOL = 1e-9
ATOL = 1e-12

#: The FPT column layout (§4.1) moved into :mod:`ecgdeli.fpt` in Stage 3, which is where it
#: belongs -- the package now owns it, and the tests import it rather than keeping a second
#: copy that could drift.
__all__ = ["ATOL", "FPT_COLUMNS", "GOLDEN_DIR", "GOLDEN_FULL_DIR", "RTOL", "register"]


@lru_cache(maxsize=1)
def register() -> dict[str, Any]:
    """The R2 fact fixture (``tests/register.toml``): bug statuses + coverage/Gate-C notes."""
    with REGISTER_PATH.open("rb") as fh:
        return tomllib.load(fh)


def _load(path: Path) -> dict[str, npt.NDArray[Any]]:
    with np.load(path, allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


@pytest.fixture(scope="session")
def golden() -> Callable[[str], dict[str, npt.NDArray[Any]]]:
    """Load a golden by name, e.g. ``golden("filtering/isoline_1000hz")``.

    A missing **Tier-1** golden is a hard failure: it is committed, so its
    absence means the repo is broken. A missing **Tier-2/3** golden only skips,
    because those are generated on demand by ``make goldens-deep`` /
    ``make goldens-broad`` and are not expected to exist on a fresh clone.
    """

    def _golden(name: str) -> dict[str, npt.NDArray[Any]]:
        tier1 = GOLDEN_DIR / f"{name}.npz"
        if tier1.exists():
            return _load(tier1)

        full = GOLDEN_FULL_DIR / f"{name}.npz"
        if full.exists():
            return _load(full)

        if name.startswith(("deep/", "broad/")):
            pytest.skip(f"Tier-2/3 golden {name!r} not generated; run `make goldens-deep`")
        raise FileNotFoundError(
            f"Tier-1 golden {name!r} is missing from {tier1}. "
            "It is committed -- regenerate it with `make goldens`."
        )

    return _golden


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

    The two sentinels are compared as sentinels, not as numbers (§4.1):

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
