# Test: a `max` over a display the program appends to may return any element (wala/ML#1521).


def sink(v):
    return v


xs = [1, 2]
xs.append(9)
assert sink(max(xs)) == 9
