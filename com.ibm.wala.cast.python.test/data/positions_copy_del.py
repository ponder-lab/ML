# Test: a list copy whose first element is deleted (wala/ML#1486).


def sink(v):
    return v


xs = list([51, 52])
del xs[0]
assert sink(xs[0]) == 52
