# Test: one call of `cv2.imread` with its default flags beside one with `IMREAD_GRAYSCALE`. The
# defaulted call reads a color image whether or not the two calls share a node (wala/ML#1478).
import os
import tempfile

import cv2
import numpy as np


def consume(t):
    return t


def consume_gray(t):
    return t


path = os.path.join(tempfile.mkdtemp(), "a.png")
cv2.imwrite(path, np.zeros((48, 64, 3), dtype=np.uint8))
color = cv2.imread(path)
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
assert color.shape == (48, 64, 3) and gray.shape == (48, 64)
consume(color)
consume_gray(gray)
