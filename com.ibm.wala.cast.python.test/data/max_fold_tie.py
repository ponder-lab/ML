# Test: a `max` over a display of equal numbers returns the first of them (wala/ML#1521).


def sink(v):
    return v


assert sink(max([1, 1.0])) == 1
