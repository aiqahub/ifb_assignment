import pytest
from benchmarks.profile import geometry


@pytest.mark.parametrize("n,bm,bn,causal,expected", [
    (1024,32,32,False,(128,4096)),
    (1024,64,64,False,(64,1024)),
    (1024,32,32,True,(128,2112)),
    (1024,64,64,True,(64,544)),
    (65,32,64,False,(12,24)),
    (65,32,64,True,(12,16)),
])
def test_geometry(n,bm,bn,causal,expected):
    assert geometry(n,4,bm,bn,causal) == expected
