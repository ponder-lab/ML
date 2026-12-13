# Test: `cv2.imread` with `IMREAD_GRAYSCALE` reads `(h, w)` of `uint8` (wala/ML#1478).
import os
import tempfile

import cv2
import numpy as np


def consume(t):
    return t


path = os.path.join(tempfile.mkdtemp(), "a.png")
cv2.imwrite(path, np.zeros((48, 64, 3), dtype=np.uint8))
img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
assert img.shape == (48, 64) and img.dtype == np.uint8
consume(img)
