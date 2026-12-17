# Test: a `items` on an instance of a class that extends `dict` (wala/ML#1500).


class MyDict(dict):
    __setattr__ = dict.__setitem__
    __getattr__ = dict.__getitem__

    def describe(self):
        return len(self)


def sink(v):
    return v


d = MyDict()
d["a"] = 491
for k, v in d.items():
    assert sink(v) == 491
