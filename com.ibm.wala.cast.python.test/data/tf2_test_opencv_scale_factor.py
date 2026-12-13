# Test: boxes scaled by the factor an image's rescale computes from its height and width. The
# image `cv2.imread` reads is an array, so its height and width are Python ints and the factor a
# Python number, which keeps the boxes' shape (wala/ML#1478).
import os
import tempfile

import cv2
import numpy as np


def consume(t):
    return t


def imrescale(img, scale):
    h, w = img.shape[:2]
    scale_factor = min(max(scale) / max(h, w), min(scale) / min(h, w))
    new_size = (int(w * float(scale_factor) + 0.5), int(h * float(scale_factor) + 0.5))
    return cv2.resize(img, new_size, interpolation=cv2.INTER_LINEAR), scale_factor


def boxes(n):
    rows = []
    for _ in range(n):
        rows.append([1.0, 2.0, 3.0, 4.0])
    return np.array(rows, dtype=np.float32)


path = os.path.join(tempfile.mkdtemp(), "a.png")
cv2.imwrite(path, np.zeros((48, 64, 3), dtype=np.uint8))
img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
img, scale_factor = imrescale(img, (800, 1333))
scaled = boxes(2) * scale_factor
assert scaled.shape == (2, 4) and scaled.dtype == np.float32
consume(scaled)
