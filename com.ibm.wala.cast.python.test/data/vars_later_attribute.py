# Test: an attribute written after construction is among `vars(obj)`'s entries (wala/ML#1497).


def sink(v):
    return v


class Cfg:
    def __init__(self):
        self.width = 0


cfg = Cfg()
cfg.extra = 381
assert sink(vars(cfg)["extra"]) == 381
