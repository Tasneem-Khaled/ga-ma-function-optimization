import pytest

from benchmarks.ackley import ackley


def test_ackley_at_optimum():
    assert ackley([0, 0]) == pytest.approx(0.0)


def test_ackley_known_point():
    result = ackley([1, 1])
    assert result == pytest.approx(3.625384938, abs=1e-6)


def test_ackley_symmetry():
    assert ackley([1, 2]) == pytest.approx(ackley([-1, -2]))


def test_ackley_returns_number():
    result = ackley([0.5, 0.5])
    assert isinstance(result, (int, float))