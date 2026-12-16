# A buffer that `np.hstack` extends with each chunk read from bytes, of a shape the analysis doesn't
# know, and then trims, so the buffer operand may hold the call's own result: the result keeps the
# buffer's rank, with a length the analysis can't bound (wala/ML#1507).
import numpy as np


def consume(t):
    pass


class Buffer:

    def __init__(self):
        self.data = np.zeros(2400)

    def parse(self, raw):
        chunk = np.frombuffer(raw, "int16")
        self.data = np.hstack((self.data, chunk))
        self.data = self.data[-2400:]
        assert self.data.shape == (2400,)
        consume(self.data)


buffer = Buffer()
for _ in range(3):
    buffer.parse(bytes(160))
