"""Structural guards. Seeded in Stage 0; they grow teeth as code lands.

Both guards pass trivially on today's near-empty package -- which is the point.
They are *live from day one*, so the invariant can never be violated in the
first place, rather than being retrofitted after something has already broken.

* **D4 guard** -- ``_matlab/`` may not import ``fpt.py``. If the 0-based facade
  leaks into the 1-based parity-tested core, the golden gate is gone (§4.1).
* **Stage-1 guard** -- no bare NumPy defaults in ``src/``. ``np.round`` is
  banker's rounding where MATLAB rounds half away from zero; ``np.quantile``
  is linear where MATLAB is Hazen; ``np.std`` is ``ddof=0`` where MATLAB is
  ``ddof=1``. Each is silently wrong, ~30-60 times over. Use ``ecgdeli.compat``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src" / "ecgdeli"
MATLAB_PKG = SRC / "_matlab"

#: module -> attributes whose NumPy/SciPy default semantics differ from MATLAB's.
BANNED_ATTRS: dict[str, dict[str, str]] = {
    "numpy": {
        "round": "banker's rounding; MATLAB rounds half away from zero -> compat.mround",
        "quantile": "linear interpolation; MATLAB uses Hazen -> compat.mquantile",
        "nanquantile": "linear interpolation; MATLAB uses Hazen -> compat.mquantile",
        "std": "ddof=0; MATLAB std is ddof=1 -> compat.mstd",
        "var": "ddof=0; MATLAB var is ddof=1 -> compat.mvar",
        "argsort": "not stable by default; MATLAB sort is stable -> compat.argsort_stable",
    },
    "scipy.signal": {
        "decimate": "filters at r=1; MATLAB passes through -> compat.mdecimate",
        "filtfilt": "different padlen/padtype defaults -> compat.mfiltfilt",
        "find_peaks": "returns plateau midpoints; MATLAB returns the first -> compat.mfindpeaks",
    },
}

#: compat.py is where the correct wrappers are *defined*, so it necessarily
#: calls the raw primitives. It is the one place allowed to.
EXEMPT = {SRC / "compat.py"}


def _python_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if p not in EXEMPT)


def _import_aliases(tree: ast.AST) -> dict[str, str]:
    """Map local name -> canonical module, for `import numpy as np` etc."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                aliases[a.asname or a.name.split(".")[0]] = a.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                aliases[a.asname or a.name] = f"{node.module}.{a.name}"
    return aliases


@pytest.mark.parametrize("path", _python_files(SRC), ids=lambda p: p.name)
def test_no_bare_numpy_defaults(path: Path) -> None:
    tree = ast.parse(path.read_text(), filename=str(path))
    aliases = _import_aliases(tree)
    violations: list[str] = []

    for node in ast.walk(tree):
        # `np.round(...)` / `signal.decimate(...)`
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            module = aliases.get(node.value.id, node.value.id)
            for banned_mod, attrs in BANNED_ATTRS.items():
                if module == banned_mod and node.attr in attrs:
                    violations.append(
                        f"{path.name}:{node.lineno} {module}.{node.attr} -- {attrs[node.attr]}"
                    )

        # `from numpy import round` -- banned at the import, before it is ever called
        if isinstance(node, ast.ImportFrom) and node.module in BANNED_ATTRS:
            attrs = BANNED_ATTRS[node.module]
            for a in node.names:
                if a.name in attrs:
                    violations.append(
                        f"{path.name}:{node.lineno} from {node.module} "
                        f"import {a.name} -- {attrs[a.name]}"
                    )

    assert not violations, "Use ecgdeli.compat instead:\n  " + "\n  ".join(violations)


@pytest.mark.parametrize("path", _python_files(MATLAB_PKG), ids=lambda p: p.name)
def test_matlab_core_never_imports_the_facade(path: Path) -> None:
    """D4: `_matlab/` stays 1-based with its sentinels intact."""
    tree = ast.parse(path.read_text(), filename=str(path))
    forbidden = {"ecgdeli.fpt", "ecgdeli.api"}
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in forbidden:
            violations.append(f"{path.name}:{node.lineno} from {node.module} import ...")
        elif isinstance(node, ast.Import):
            violations.extend(
                f"{path.name}:{node.lineno} import {a.name}"
                for a in node.names
                if a.name in forbidden
            )

    assert not violations, (
        "_matlab/ must not import the 0-based facade -- it would let 0-based "
        "indices leak into the parity-tested core (PORTING-PLAN.md §4.1):\n  "
        + "\n  ".join(violations)
    )
