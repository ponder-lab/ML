# `tuple` returns a tuple of its argument's elements (wala/ML#1129).


def sink_tuple_list(v):
    return v


def sink_tuple_dict(v):
    return v


def sink_tuple_iterated(v):
    return v


def sink_tuple_unpacked(v):
    return v


def sink_tuple_loop(v):
    return v


class Countdown:
    def __init__(self, start):
        self.current = start

    def __iter__(self):
        return self

    def __next__(self):
        if self.current <= 0:
            raise StopIteration
        self.current -= 1
        return self.current + 1


assert sink_tuple_list(tuple([3, 4])[1]) == 4
assert sink_tuple_dict(tuple({"a": 5})[0]) == "a"
assert sink_tuple_iterated(tuple(Countdown(2))[0]) == 2
first, second = tuple([6, 7])
assert sink_tuple_unpacked(second) == 7
for e in tuple([8, 9]):
    assert sink_tuple_loop(e) in (8, 9)
