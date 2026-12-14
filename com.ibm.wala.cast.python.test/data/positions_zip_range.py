# Test: a tuple `zip` holds over a `range` (wala/ML#1486).


def sink(v):
    return v


assert sink(list(zip(range(3), [61, 62, 63]))[1][0]) == 1
