# `any` iterates its argument and returns a Boolean (wala/ML#1129).


def sink_any(v):
    return v


class Flags:
    def __iter__(self):
        return self

    def __next__(self):
        raise StopIteration


assert sink_any(any([0, 1])) is True
assert any(Flags()) is False
