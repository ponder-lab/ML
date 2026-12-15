# Test: every value an attribute may hold is among `vars(obj)`'s entries (wala/ML#1497).


def sink(v):
    return v


class Cfg:
    def __init__(self, wide):
        self.width = 441 if wide else 442


assert sink(vars(Cfg(True))["width"]) == 441
assert sink(vars(Cfg(False))["width"]) == 442
