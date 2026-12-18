# Test: a `max` over a display whose element is no constant may return any element (wala/ML#1521).
import os


def sink(v):
    return v


n = int(os.environ.get("N", "3"))
assert sink(max([n, 1])) == 3
