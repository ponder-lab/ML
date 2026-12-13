import random

import numpy as np

# A numpy batcher over a random sample, each element an array of rank 2: the batch is
# `(batch_size, length, 5)`. The batcher's arity comes from the sample's `k` (wala/ML#851) and the
# trailing axis from the elements, which the list's own read keeps (wala/ML#1358).


def consume(b):
    pass


class Data:
    def __init__(self):
        self.arrays = [np.zeros((3000, 5)), np.zeros((3000, 5)), np.zeros((3000, 5))]

    def batch(self, batch_size, length):
        batch_arrays = random.sample(self.arrays, k=batch_size)
        batch_data = [self._window(a, length) for a in batch_arrays]
        return np.array(batch_data)

    def _window(self, data, length):
        return np.zeros((length, 5))


batch = Data().batch(2, 16)
assert batch.shape == (2, 16, 5), batch.shape
consume(batch)
