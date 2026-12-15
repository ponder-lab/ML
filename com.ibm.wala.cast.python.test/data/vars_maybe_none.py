# Test: `vars` of a value that may be `None` holds the attributes of the object it may be
# (wala/ML#1497).


def sink(v):
    return v


class Cfg:
    def __init__(self):
        self.width = 451


def pick(flag):
    return Cfg() if flag else None


assert sink(vars(pick(True))["width"]) == 451
