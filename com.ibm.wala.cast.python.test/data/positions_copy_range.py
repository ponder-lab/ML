# Test: a list copy of a `range` (wala/ML#1486).


def sink(v):
    return v


assert sink(list(range(3))[1]) == 1
