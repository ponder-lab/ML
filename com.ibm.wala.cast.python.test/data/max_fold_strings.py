# Test: a `max` over a display of strings may return any element (wala/ML#1521).


def sink(v):
    return v


assert sink(max(["a", "b"])) == "b"
