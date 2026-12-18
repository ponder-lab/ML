# Test: a `max` over a list display that a comprehension and `zip` only read returns its largest
# element alone (wala/ML#1521).


def sink(v):
    return v


def build():
    ks = [1, 5, 10, 50]
    names = [f"top_{x}" for x in ks]
    k = max(ks)
    for a, b in zip(ks, names):
        pass
    return k


assert sink(build()) == 50
