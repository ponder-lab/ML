# Test: a `values` on an instance of a class that extends `dict` (wala/ML#1500).


class MyDict(dict):
    __setattr__ = dict.__setitem__
    __getattr__ = dict.__getitem__

    def describe(self):
        return len(self)


def sink(v):
    return v


d = MyDict()
d["a"] = 481
for v in d.values():
    assert sink(v) == 481
