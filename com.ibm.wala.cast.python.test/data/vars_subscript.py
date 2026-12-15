# Test: an attribute read back from `vars(obj)` by its name (wala/ML#1497).


def sink(v):
    return v


class Cfg:
    def __init__(self):
        self.width = 371


assert sink(vars(Cfg())["width"]) == 371
