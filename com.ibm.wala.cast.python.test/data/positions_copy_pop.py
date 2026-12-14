# Test: a list copy whose first element is popped (wala/ML#1486).


def sink(v):
    return v


xs = list([41, 42])
xs.pop(0)
assert sink(xs[0]) == 42
