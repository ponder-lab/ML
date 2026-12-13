# Test: an image's metadata, `np.array` of a concatenation of the shape tuples a `dict` copy holds
# and of a `tuple` call on a one-element list of the scale factor a rescale computes from the
# image's height and width, is a vector of unresolved length (wala/ML#1478).
import numpy as np


def consume(t):
    return t


def imrescale(img, scale):
    h, w = img.shape[:2]
    scale_factor = min(max(scale) / max(h, w), min(scale) / min(h, w))
    return img, scale_factor


def compose_image_meta(img_meta_dict):
    ori_shape = img_meta_dict["ori_shape"]
    img_shape = img_meta_dict["img_shape"]
    pad_shape = img_meta_dict["pad_shape"]
    scale_factor = img_meta_dict["scale_factor"]
    flip = 1 if img_meta_dict["flip"] else 0
    return np.array(
        ori_shape + img_shape + pad_shape + tuple([scale_factor]) + tuple([flip])
    ).astype(np.float32)


img = np.zeros((48, 64, 3), dtype=np.uint8)
ori_shape = img.shape
img, scale_factor = imrescale(img, (800, 1333))
img_meta_dict = dict(
    {
        "ori_shape": ori_shape,
        "img_shape": img.shape,
        "pad_shape": img.shape,
        "scale_factor": scale_factor,
        "flip": False,
    }
)
meta = compose_image_meta(img_meta_dict)
assert meta.shape == (11,) and meta.dtype == np.float32
consume(meta)
