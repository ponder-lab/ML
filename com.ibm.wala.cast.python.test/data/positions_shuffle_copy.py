# Test: a list copy shuffled by `random.shuffle` (wala/ML#1486).

import random


def sink(v):
    return v


xs = list([331, 332])
random.shuffle(xs)
assert sink(xs[0]) in (331, 332)
