# Test: an empty list copy extended by `+=` (wala/ML#1486).


def sink(v):
    return v


xs = list([])
xs += [231]
assert sink(xs[0]) == 231
