# Test: a `get` on an instance of a class that extends `dict` (wala/ML#1500).


class MyDict(dict):
    __setattr__ = dict.__setitem__
    __getattr__ = dict.__getitem__

    def describe(self):
        return len(self)


def sink(v):
    return v


d = MyDict()
d["a"] = 461
assert sink(d.get("a", 462)) == 461
