# A tensor a module assigns at its top level, imported by name (wala/ML#1456).
from pkg.consts import ONES


def consume(x):
    assert x.shape == (2,)
    assert x.dtype.name == "int32"


consume(ONES)
