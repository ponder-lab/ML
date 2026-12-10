# A name a module binds twice at its top level, imported by name (wala/ML#1456).
from pkg.rebind import X


def consume(x):
    assert x.shape == (2,)
    assert x.dtype.name == "int32"


consume(X)
