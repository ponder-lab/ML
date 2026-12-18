# Test: a one-argument `max` over a list display of integer constants returns its largest element
# alone (wala/ML#1521).


def sink(v):
    return v


assert sink(max([1, 5, 10, 50])) == 50
