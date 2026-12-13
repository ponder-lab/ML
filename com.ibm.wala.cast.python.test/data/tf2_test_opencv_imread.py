# Test: `cv2.imread` with its default flags reads a color image, `(h, w, 3)` of `uint8`
# (wala/ML#1478).
import os
import tempfile

import cv2
import numpy as np


def consume(t):
    return t


path = os.path.join(tempfile.mkdtemp(), "a.png")
cv2.imwrite(path, np.zeros((48, 64, 3), dtype=np.uint8))
img = cv2.imread(path)
assert img.shape == (48, 64, 3) and img.dtype == np.uint8
consume(img)
