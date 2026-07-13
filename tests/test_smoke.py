"""Stage 0 smoke tests: the package imports and the rig's helpers behave."""

from __future__ import annotations

import numpy as np
import pytest

import ecgdeli
from ecgdeli._fidelity import fidelity
from tests.conftest import assert_fpt_equal


def test_package_imports() -> None:
    assert ecgdeli.__version__


def test_fidelity_defaults_to_matlab() -> None:
    """D1: bug-for-bug replication is the *default*; fixes are opt-in."""
    assert ecgdeli.get_fidelity() == "matlab"
    assert ecgdeli.strict_matlab() is True


def test_fidelity_context_manager_restores() -> None:
    with fidelity("fixed"):
        assert ecgdeli.get_fidelity() == "fixed"
        assert ecgdeli.strict_matlab() is False
    assert ecgdeli.get_fidelity() == "matlab"


def test_fidelity_rejects_garbage() -> None:
    with pytest.raises(ValueError, match=r"matlab.*fixed"):
        ecgdeli.set_fidelity("bug-compatible")  # type: ignore[arg-type]
    assert ecgdeli.get_fidelity() == "matlab"


class TestAssertFptEqual:
    """The FPT comparator is load-bearing for every later stage; test it now."""

    def test_identical_tables_pass(self) -> None:
        fpt = np.array([[0.0, 1.0, np.nan, 5.0]])
        assert_fpt_equal(fpt, fpt.copy())

    def test_one_sample_shift_fails(self) -> None:
        with pytest.raises(AssertionError, match="differ"):
            assert_fpt_equal(np.array([[100.0]]), np.array([[101.0]]))

    def test_zero_sentinel_is_not_a_number(self) -> None:
        """`0` means 'not detected'. It must never compare equal to sample 0."""
        with pytest.raises(AssertionError, match=r"zero .* sentinel"):
            assert_fpt_equal(np.array([[0.0]]), np.array([[1e-13]]))

    def test_nan_sentinel_must_match_structurally(self) -> None:
        with pytest.raises(AssertionError, match="NaN sentinel"):
            assert_fpt_equal(np.array([[np.nan]]), np.array([[7.0]]))

    def test_nan_equals_nan(self) -> None:
        assert_fpt_equal(np.array([[np.nan]]), np.array([[np.nan]]))

    def test_beat_count_mismatch_is_reported_as_such(self) -> None:
        with pytest.raises(AssertionError, match="beat count"):
            assert_fpt_equal(np.zeros((3, 13)), np.zeros((4, 13)))
