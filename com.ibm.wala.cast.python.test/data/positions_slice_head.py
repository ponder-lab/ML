# Test: a tuple of unknown length keeps its positions after a slice of it (wala/ML#1487).


def sink(v):
    return v


def pair(flag):
    return (162, 163) if flag else (162,)


t = (161,) + pair(True)[1:]
rest = t[1:]
assert sink(t[0]) == 161
