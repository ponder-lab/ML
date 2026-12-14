# Test: a tuple `zip` holds over a list another function slices (wala/ML#1486).


def sink(v):
    return v


def slicer(xs):
    return xs[1:]


def zipper(xs):
    return list(zip(xs, [0, 0, 0]))[0][0]


shared = [391, 392, 393]
slicer(shared)
assert sink(zipper(shared)) == 391
