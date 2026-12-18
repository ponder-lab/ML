# Test: a `max` over a display of an integer and a float compares them as numbers (wala/ML#1521).


def sink(v):
    return v


assert sink(max([1, 2.5])) == 2.5
