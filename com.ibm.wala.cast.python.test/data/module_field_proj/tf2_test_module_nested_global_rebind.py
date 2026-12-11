# A module name a nested function rebinds under `global`, read by an importer (wala/ML#1456).
import pkg.nested_state as state


def consume(x):
    assert x.shape == (3,)
    assert x.dtype.name == "int32"


state.rescale()
consume(state.scale)
