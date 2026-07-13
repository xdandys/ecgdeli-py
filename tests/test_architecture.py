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
                if a.asname:
                    aliases[a.asname] = a.name  # import numpy as np
                else:
                    aliases[a.name] = a.name  # import scipy.signal
                    aliases.setdefault(a.name.split(".")[0], a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                aliases[a.asname or a.name] = f"{node.module}.{a.name}"
    return aliases


def _qualified_call(node: ast.Attribute, aliases: dict[str, str]) -> tuple[str, str] | None:
    """Resolve an attribute chain to ``(module, attr)``.

    Must walk the *whole* chain, not just its last link: `np.round` is one level, but
    `scipy.signal.filtfilt` is two, and a guard that only understands `ast.Name` at the
    root silently waves the latter through -- which is exactly the import style
    `compat.py` itself uses.
    """
    parts: list[str] = [node.attr]
    current: ast.expr = node.value
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    parts.append(current.id)
    parts.reverse()

    *module_parts, attr = parts
    if not module_parts:
        return None
    key = ".".join(module_parts)
    if key in aliases:
        return aliases[key], attr
    head = aliases.get(module_parts[0], module_parts[0])
    return ".".join([head, *module_parts[1:]]), attr


@pytest.mark.parametrize("path", _python_files(SRC), ids=lambda p: p.name)
def test_no_bare_numpy_defaults(path: Path) -> None:
    tree = ast.parse(path.read_text(), filename=str(path))
    aliases = _import_aliases(tree)
    violations: list[str] = []

    for node in ast.walk(tree):
        # `np.round(...)` / `signal.decimate(...)` / `scipy.signal.filtfilt(...)`
        if isinstance(node, ast.Attribute):
            resolved = _qualified_call(node, aliases)
            if resolved is not None:
                module, attr = resolved
                if attr in BANNED_ATTRS.get(module, {}):
                    violations.append(
                        f"{path.name}:{node.lineno} {module}.{attr} -- {BANNED_ATTRS[module][attr]}"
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


#: Every import style a porter could plausibly reach for. All three must be caught.
_VIOLATIONS = """
import numpy as np
import scipy.signal
from scipy.signal import filtfilt

def f(x):
    a = np.round(x)                   # plain attribute on an aliased module
    b = scipy.signal.decimate(x, 1)   # NESTED attribute -- the chain the guard once missed
    return a, b, filtfilt(x, x, x)
"""


def test_the_guard_bites() -> None:
    """A guard that cannot fail is not a guard, it is decoration.

    Until Stage 2 lands there is no real code in ``_matlab/`` for
    ``test_no_bare_numpy_defaults`` to scan, so it passes on an empty set and proves
    nothing. This runs the same logic against source that *is* violating, and pins that all
    three import styles are caught -- including ``scipy.signal.decimate``, whose two-level
    attribute chain slipped through the original single-level check.
    """
    tree = ast.parse(_VIOLATIONS)
    aliases = _import_aliases(tree)
    found: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            resolved = _qualified_call(node, aliases)
            if resolved is not None and resolved[1] in BANNED_ATTRS.get(resolved[0], {}):
                found.add(f"{resolved[0]}.{resolved[1]}")
        if isinstance(node, ast.ImportFrom) and node.module in BANNED_ATTRS:
            found.update(
                f"{node.module}.{a.name}" for a in node.names if a.name in BANNED_ATTRS[node.module]
            )

    assert found == {"numpy.round", "scipy.signal.decimate", "scipy.signal.filtfilt"}


def test_compat_is_the_one_file_that_may_call_the_primitives() -> None:
    """The exemption has to be load-bearing, not vestigial.

    If ``compat.py`` ever stops calling the raw primitives, either it has been gutted or
    someone has quietly re-implemented them elsewhere. Either way the exemption is a lie
    and should stop being granted.
    """
    compat = SRC / "compat.py"
    assert compat in EXEMPT
    assert compat not in _python_files(SRC), "the exempt file must not also be scanned"

    tree = ast.parse(compat.read_text())
    aliases = _import_aliases(tree)
    called = {
        f"{r[0]}.{r[1]}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and (r := _qualified_call(node, aliases)) is not None
        and r[1] in BANNED_ATTRS.get(r[0], {})
    }
    assert called, "compat.py calls no banned primitive -- what is it exempt *for*?"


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
