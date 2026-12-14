# Test: an empty list copy appended to (wala/ML#1486).


def sink(v):
    return v


xs = list([])
xs.append(21)
assert sink(xs[0]) == 21
