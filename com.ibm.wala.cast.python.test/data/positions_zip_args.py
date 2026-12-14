# Test: a tuple `zip` holds over a function's `*args` pack (wala/ML#1486).


def sink(v):
    return v


def h(*args):
    return list(zip(args, [0, 0]))[1][0]


assert sink(h(311, 312)) == 312
