# Test: `cv2.imread` with flags a `**` spread may pass reads an unknown shape and dtype
# (wala/ML#1478).
import os
import tempfile

import cv2
import numpy as np


def consume(t):
    return t


path = os.path.join(tempfile.mkdtemp(), "a.png")
cv2.imwrite(path, np.zeros((48, 64, 3), dtype=np.uint8))
opts = {"flags": cv2.IMREAD_GRAYSCALE}
img = cv2.imread(path, **opts)
assert img.shape == (48, 64) and img.dtype == np.uint8
consume(img)
