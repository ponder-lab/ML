# Test: a `max` over a display a function the program calls appends to may return any element
# (wala/ML#1521).


def sink(v):
    return v


def grow(xs):
    xs.append(7)


zs = [1, 2]
grow(zs)
assert sink(max(zs)) == 7
