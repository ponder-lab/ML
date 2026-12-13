# Test: `cv2.resize` keeps the image's rank, channels and dtype (wala/ML#1478).
import os
import tempfile

import cv2
import numpy as np


def consume(t):
    return t


path = os.path.join(tempfile.mkdtemp(), "a.png")
cv2.imwrite(path, np.zeros((48, 64, 3), dtype=np.uint8))
img = cv2.resize(cv2.imread(path), (32, 24), interpolation=cv2.INTER_LINEAR)
assert img.shape == (24, 32, 3) and img.dtype == np.uint8
consume(img)
