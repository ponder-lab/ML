# Test: a constant subscript of a slice of a tuple of unknown length (wala/ML#1487).


def sink(v):
    return v


def pair(flag):
    return (162, 163) if flag else (162,)


t = (161,) + pair(True)[1:]
assert sink(t[1:][0]) == 163
