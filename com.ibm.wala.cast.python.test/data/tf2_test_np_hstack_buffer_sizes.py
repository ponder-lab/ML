# Buffers of nine initial sizes that `np.hstack` extends with each chunk read from bytes, of a shape
# the analysis doesn't know: the buffer operand may hold the call's own result and has more shapes
# than the combinations the analysis enumerates, but they share their rank, so the result is still a
# vector (wala/ML#1507).
import numpy as np


def consume(t):
    pass


class Buffer:

    def __init__(self, size):
        self.data = np.zeros(size)

    def parse(self, raw):
        chunk = np.frombuffer(raw, "int16")
        self.data = np.hstack((self.data, chunk))
        consume(self.data)


for size in (10, 20, 30, 40, 50, 60, 70, 80, 90):
    buffer = Buffer(size)
    buffer.parse(bytes(160))
    assert buffer.data.shape == (size + 80,)
    buffer.parse(bytes(160))
    assert buffer.data.shape == (size + 160,)
