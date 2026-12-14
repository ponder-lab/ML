# Test: a tuple `zip` holds over list literals (wala/ML#1486).


def sink(v):
    return v


assert sink(list(zip([181, 182], [183, 184]))[1][0]) == 182
