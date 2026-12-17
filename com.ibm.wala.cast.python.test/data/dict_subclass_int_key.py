# Test: the keys of `items()` on an instance of a class that extends `dict` include an integer key,
# and not the class's method (wala/ML#1500).


class MyDict(dict):
    __setattr__ = dict.__setitem__
    __getattr__ = dict.__getitem__

    def describe(self):
        return len(self)


def sink(v):
    return v


d = MyDict()
d[7] = 511
for k, v in d.items():
    assert sink(k) == 7
