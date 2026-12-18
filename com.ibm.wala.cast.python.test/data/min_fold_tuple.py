# Test: a one-argument `min` over a tuple display of integer constants returns its smallest element
# alone (wala/ML#1521).


def sink(v):
    return v


assert sink(min((10, 12, 3))) == 3
