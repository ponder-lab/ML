# Test: a list copy sorted after it is made (wala/ML#1486).


def sink(v):
    return v


xs = list([5, 3])
xs.sort()
assert sink(xs[0]) == 3
