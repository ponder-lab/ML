# Test: an attribute passed by name through `**vars(obj)` to a constructor (wala/ML#1497).


def sink(v):
    return v


class Cfg:
    def __init__(self):
        self.width = 391


class Data:
    def __init__(self, width=None, **kwargs):
        self.width = width


assert sink(Data(**vars(Cfg()), extra=True).width) == 391
