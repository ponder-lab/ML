# `min` and `max` return one of their positional arguments, or, given one, one of its elements or
# the `default` keyword argument (wala/ML#1129).


def sink_max_literals(v):
    return v


def sink_min_literals(v):
    return v


def sink_max_parameters(v):
    return v


def sink_max_accumulated(v):
    return v


def sink_max_list(v):
    return v


def sink_min_tuple(v):
    return v


def sink_max_default(v):
    return v


def sink_max_key(v):
    return v


def sink_max_starred(v):
    return v


def sink_max_generator_expression(v):
    return v


def sink_max_generator(v):
    return v


def lengths(feats):
    for f in feats:
        yield len(f)


def pick(a, b):
    return max(a, b)


assert sink_max_literals(max(3, 5)) == 5
assert sink_min_literals(min(2, 8, 6)) == 2
assert sink_max_parameters(pick(4, 7)) == 7
m = 0
for f in [[1, 2], [3]]:
    m = max(m, len(f))
assert sink_max_accumulated(m) == 2
assert sink_max_list(max([1, 6])) == 6
assert sink_min_tuple(min((10, 12))) == 10
assert sink_max_default(max([], default=9)) == 9
assert sink_max_key(max([1, -11], key=abs)) == -11
rest = [8, 2]
assert sink_max_starred(max(1, *rest)) == 8
assert sink_max_generator_expression(max(len(f) for f in [[1, 2], [3]])) == 2
assert sink_max_generator(max(lengths([[4], [5, 6, 7]]))) == 3
