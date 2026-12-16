# Test: a `pop` on an instance of a class that extends `dict` (wala/ML#1500).


class MyDict(dict):
    __setattr__ = dict.__setitem__
    __getattr__ = dict.__getitem__

    def describe(self):
        return len(self)


def sink(v):
    return v


d = MyDict()
d["a"] = 471
assert sink(d.pop("a", 472)) == 471
