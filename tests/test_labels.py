import numpy as np
import pytest
from src.labels import to_train, to_disk, regions

def test_round_trip_without_mutation():
    raw = np.array([0,1,2,4], dtype=np.uint8).reshape(1,2,2)
    internal = to_train(raw)
    np.testing.assert_array_equal(internal.flatten(), [0,1,2,3])
    np.testing.assert_array_equal(raw.flatten(), [0,1,2,4])
    np.testing.assert_array_equal(to_disk(internal), raw)

@pytest.mark.parametrize('function,invalid', [(to_train,3),(to_disk,4),(to_train,1.5)])
def test_invalid(function, invalid):
    with pytest.raises(ValueError):
        function(np.array([invalid]))

def test_nested_regions():
    wt,tc,et = regions(np.array([0,1,2,4]))
    np.testing.assert_array_equal(wt,[0,1,1,1])
    np.testing.assert_array_equal(tc,[0,1,0,1])
    np.testing.assert_array_equal(et,[0,0,0,1])
    assert np.all(et <= tc) and np.all(tc <= wt)
