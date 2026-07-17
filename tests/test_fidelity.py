"""The Fixes registry (``ecgdeli._fidelity``): ``fix_active`` and the ``only_fix`` primitive.

The registry is the single switchable fidelity surface. These tests pin its contract: the
default follows the global mode (F1), ``only_fix`` overrides exactly one bug independent of the
mode and of every other bug, and the surface is exactly the documented set of ids.
"""

from __future__ import annotations

import pytest

from ecgdeli._fidelity import _FIXES, _OVERRIDES, fidelity, fix_active, only_fix

#: The switchable output-affecting surface (register.toml [taxonomy] class="output-affecting",
#: minus B38 which has no switch and B17 which is retracted). If this set changes, the fidelity
#: surface changed -- update _FIXES and this pin together, on purpose.
_EXPECTED_IDS = frozenset(
    {
        "B3",
        "B4",
        "B5",
        "B6",
        "B7",
        "B7b",
        "B9",
        "B11",
        "B15",
        "B16",
        "B22",
        "B23",
        "B25",
        "B26",
        "B27",
        "B30",
        "B45",
        "B46",
        "B47",
    }
)


def test_the_registry_is_exactly_the_documented_surface() -> None:
    assert set(_FIXES) == _EXPECTED_IDS
    assert len(_FIXES) == 19
    assert all(desc.strip() for desc in _FIXES.values()), "every fix needs a rationale"


def test_no_overrides_leak_between_tests() -> None:
    """The module-global override map must be empty outside a ``only_fix`` block."""
    assert _OVERRIDES == {}


def test_fix_active_follows_the_global_mode() -> None:
    """Default is bug-for-bug: matlab -> all fixes inactive, fixed -> all active (F1)."""
    assert fix_active("B22") is False  # default mode is "matlab"
    with fidelity("fixed"):
        assert fix_active("B22") is True
    assert fix_active("B22") is False


def test_unknown_id_raises() -> None:
    with pytest.raises(KeyError, match="not a switchable fix"):
        fix_active("B999")
    with pytest.raises(KeyError, match="not a switchable fix"), only_fix("B999"):
        pass


def test_only_fix_flips_exactly_one_bug_and_restores() -> None:
    with only_fix("B11"):
        assert fix_active("B11") is True
        assert fix_active("B9") is False, "only_fix must not touch other bugs"
    assert fix_active("B11") is False
    assert _OVERRIDES == {}, "the override must be cleaned up on exit"


def test_only_fix_overrides_the_global_mode_both_directions() -> None:
    # Activate one fix while the global mode is matlab.
    with only_fix("B15"):
        assert fix_active("B15") is True
        assert fix_active("B9") is False  # everything else stays at the matlab default
    # Withhold one fix while the global mode is fixed.
    with fidelity("fixed"), only_fix("B15", active=False):
        assert fix_active("B15") is False
        assert fix_active("B9") is True  # everything else stays at the fixed default


def test_only_fix_nests_and_restores_the_previous_override() -> None:
    with only_fix("B46", active=True):
        assert fix_active("B46") is True
        with only_fix("B46", active=False):
            assert fix_active("B46") is False
        assert fix_active("B46") is True, "the inner block must restore the outer override"
    assert "B46" not in _OVERRIDES
