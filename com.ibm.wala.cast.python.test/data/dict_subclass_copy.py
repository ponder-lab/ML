# Test: a `copy` of an instance of a class that extends `dict` holds the stored entry, not the
# class's method (wala/ML#1500).


class MyDict(dict):
    __setattr__ = dict.__setitem__
    __getattr__ = dict.__getitem__

    def describe(self):
        return len(self)


def sink(v):
    return v


d = MyDict()
d["a"] = 501
e = d.copy()
for v in e.values():
    assert sink(v) == 501
