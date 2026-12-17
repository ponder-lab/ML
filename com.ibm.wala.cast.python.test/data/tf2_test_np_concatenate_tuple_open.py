# Tuple literals concatenated by `np.concatenate` in a loop, in a program that may add an element the
# analysis does not record to any list: `grow` is named but never called, so its parameter may be
# any list. A tuple cannot gain an element, so the concatenation keeps its operands' dtype.
import numpy as np


def grow(xs, y):
    xs.extend(y)


HOOKS = {"grow": grow}


def consume(c):
    pass


def concatenate_all(parts):
    acc = parts[0]
    for part in parts[1:]:
        acc = np.concatenate((acc, part), axis=0)
    return acc


result = concatenate_all((np.ones([2, 3]), np.ones([4, 3])))
consume(result)
assert result.dtype == np.float64
assert result.shape == (6, 3)
