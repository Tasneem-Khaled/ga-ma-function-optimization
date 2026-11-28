from benchmarks.rastrigin import rastrigin
from benchmarks.rastrigin import reference_x ,REFERENCE_F
import pytest
def test_rastrigin_outbounds():
    with pytest.raises(ValueError):
        rastrigin([6,0])

def test_min_global():
    assert rastrigin(reference_x(6))== REFERENCE_F

def test_reference_len():
    assert len(reference_x(6)) == 6

def test_rastrigin_onbounds():
    assert isinstance(rastrigin([-5.12,0]),(int,float))

