# Test: an attribute passed by name through `**vars(obj)` (wala/ML#1497).


def sink(v):
    return v


class Cfg:
    def __init__(self):
        self.width = 361


def take(width=None):
    return sink(width)


assert take(**vars(Cfg())) == 361
