# Test: `np.array` of a list a loop grows with `append`, each element a list display of four
# numbers computed from the loop's item. Each element has shape `(4,)`, so the result has shape
# `(n, 4)` with `n` a count the analysis does not compute (wala/ML#1358).
import numpy as np


def consume(t):
    return t


def parse(annotations):
    boxes = []
    for annotation in annotations:
        x1, y1, w, h = annotation
        box = [y1, x1, y1 + h - 1, x1 + w - 1]
        boxes.append(box)
    boxes = np.array(boxes, dtype=np.float32)
    assert boxes.shape == (2, 4), boxes.shape
    assert boxes.dtype == np.float32, boxes.dtype
    consume(boxes)


parse([(1.0, 2.0, 3.0, 4.0), (5.0, 6.0, 7.0, 8.0)])
