# Test: `cv2.cvtColor` with `COLOR_BGR2RGB` keeps the image's shape and dtype (wala/ML#1478).
import os
import tempfile

import cv2
import numpy as np


def consume(t):
    return t


path = os.path.join(tempfile.mkdtemp(), "a.png")
cv2.imwrite(path, np.zeros((48, 64, 3), dtype=np.uint8))
img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
assert img.shape == (48, 64, 3) and img.dtype == np.uint8
consume(img)
