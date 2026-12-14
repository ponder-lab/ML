# Test: a list copy of a dict's items (wala/ML#1486).


def sink(v):
    return v


d = {"a": 81, "b": 82}
assert sink(list(d.items())[1][1]) == 82
