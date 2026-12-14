# Test: a column `zip(*rows)` holds, over rows appended to a list (wala/ML#1486).


def sink(v):
    return v


rows = []
rows.append([411, 421])
rows.append([412, 422])
assert sink(list(zip(*rows))[1][0]) == 421
