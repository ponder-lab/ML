# Test: a list copy reversed after it is made (wala/ML#1486).


def sink(v):
    return v


xs = list((11, 12))
xs.reverse()
assert sink(xs[0]) == 12
