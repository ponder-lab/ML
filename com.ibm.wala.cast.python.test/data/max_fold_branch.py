# Test: a `max` over a display whose element may be either of two constants may return any element
# (wala/ML#1521).
import os


def sink(v):
    return v


x = 1 if os.environ.get("X") else 5
assert sink(max([x, 3])) == 5
