# Test: a list copy of an `enumerate` (wala/ML#1486).


def sink(v):
    return v


assert sink(list(enumerate([71, 72]))[1][1]) == 72
