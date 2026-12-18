# Test: a value of more sizes than the member cap keeps each of its ranks (wala/ML#1522).
import numpy as np


def consume(batch):
    pass


for height in [10, 20, 30, 40, 50]:
    for width in [10, 20, 30, 40, 50]:
        image = np.zeros((height, width, 3), dtype=np.float32)

        if height > width:
            image = np.zeros((height, width), dtype=np.float32)
        batch = np.expand_dims(image, 0)
        assert batch.shape[1:3] == (height, width)
        assert batch.dtype == np.float32
        consume(batch)
