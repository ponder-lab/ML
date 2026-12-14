# Test: a tuple `zip` holds over a slice of a literal (wala/ML#1486).


def sink(v):
    return v


assert sink(list(zip([161, 162, 163][1:], [0, 0]))[0][0]) == 162
