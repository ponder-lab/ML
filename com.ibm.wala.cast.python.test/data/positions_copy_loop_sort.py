# Test: a list copy read before a sort, in a loop (wala/ML#1486).


def sink(v):
    return v


for _ in range(2):
    xs = list([382, 381])
    sink(xs[0])
    xs.sort()
