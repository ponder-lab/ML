# Test: a list copy of a slice of a literal (wala/ML#1486).


def sink(v):
    return v


assert sink(list([161, 162, 163][1:])[0]) == 162
