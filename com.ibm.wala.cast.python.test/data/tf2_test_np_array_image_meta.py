# Test: an image's metadata, `np.array` of a concatenation of shape tuples a helper is passed and of
# `tuple` calls on one-element lists, is a vector. The shapes reach the helper as parameters, so
# their lengths are not read, and the vector's length is unresolved (wala/ML#1478).
import numpy as np


def consume(t):
    return t


def compose_image_meta(ori_shape, img_shape, pad_shape, scale_factor, flip):
    flip = 1 if flip else 0
    return np.array(
        ori_shape + img_shape + pad_shape + tuple([scale_factor]) + tuple([flip])
    ).astype(np.float32)


img = np.zeros((48, 64, 3), dtype=np.uint8)
meta = compose_image_meta(img.shape, img.shape, img.shape, 1.5, False)
assert meta.shape == (11,) and meta.dtype == np.float32
consume(meta)
