# `all` iterates its argument and returns a Boolean (wala/ML#1129).


def sink_all(v):
    return v


class Flags:
    def __iter__(self):
        return self

    def __next__(self):
        raise StopIteration


assert sink_all(all([0, 1])) is False
assert all(Flags()) is True
