# Test: a method is not among `vars(obj)`'s entries, since it lives on the class (wala/ML#1497).


def sink(v):
    return v


class Cfg:
    def __init__(self):
        self.width = 0

    def run(self):
        return 1


def take(width=None, run=None):
    return sink(run)


assert take(**vars(Cfg())) is None
