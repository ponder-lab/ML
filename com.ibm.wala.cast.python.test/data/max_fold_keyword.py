# Test: a `max` with a `key` keyword argument may return any element (wala/ML#1521).


def sink(v):
    return v


assert sink(max([1, -11], key=abs)) == -11
