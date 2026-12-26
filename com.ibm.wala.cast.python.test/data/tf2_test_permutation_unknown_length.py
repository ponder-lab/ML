import os

import numpy as np


def consume_positional(a):
    pass


def consume_mixed(a):
    pass


def consume_array_or_integer(a):
    pass


def consume_rows(a):
    pass


def consume_stacked(a):
    pass


# An integer the analysis does not fold. The draw takes its argument by position only. The permutation is still a shuffled `arange(n)`: a vector
# of indices, never the integer's own scalar shape.
n = int(5e2)

positional = np.random.permutation(n)
assert positional.shape == (500,), positional.shape
assert positional.dtype == np.int64, positional.dtype
consume_positional(positional)

# An integer that is a literal on one path and of unknown value on the other.
m = 4
if os.environ.get("PERMUTATION_LENGTH") is None:
    m = int(7.0)

mixed = np.random.permutation(m)
assert mixed.shape == (7,), mixed.shape
assert mixed.dtype == np.int64, mixed.dtype
consume_mixed(mixed)

# An argument that is an integer on one path and an array on the other: the draw is a vector of
# indices on the first and a shuffled copy of the array on the second.
y = 4
if os.environ.get("PERMUTATION_LENGTH") is None:
    y = np.ones(3)

array_or_integer = np.random.permutation(y)
assert array_or_integer.shape == (3,), array_or_integer.shape
assert array_or_integer.dtype == np.float64, array_or_integer.dtype
consume_array_or_integer(array_or_integer)

# Indexing rows with the permutation keeps the axis it indexes.
x = np.random.normal(0, 1, (n, 7))
rows = x[positional,]
assert rows.shape == (500, 7), rows.shape
assert rows.dtype == np.float64, rows.dtype
consume_rows(rows)

stacked = np.stack((x, rows), axis=2)
assert stacked.shape == (500, 7, 2), stacked.shape
assert stacked.dtype == np.float64, stacked.dtype
consume_stacked(stacked)
