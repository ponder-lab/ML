# Test: a `max` over a display the program overwrites an element of may return any element
# (wala/ML#1521).


def sink(v):
    return v


ys = [3, 4]
ys[0] = 1
assert sink(max(ys)) == 4
