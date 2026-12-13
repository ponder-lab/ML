# Test: an array of boxes a data loader builds from the annotations `pycocotools`'s `COCO` class
# loads. An annotation's `bbox` is a list of four Python floats, so each box is a list of four
# numbers and the array is `(n, 4)`, or `(0, 4)` where no annotation passes the filter
# (wala/ML#1478).
import json
import os
import tempfile

import numpy as np
from pycocotools.coco import COCO


def consume(t):
    return t


def parse(ann_info):
    gt_bboxes = []
    for ann in ann_info:
        if ann.get("ignore", False):
            continue
        x1, y1, w, h = ann["bbox"]
        if ann["area"] <= 0 or w < 1 or h < 1:
            continue
        gt_bboxes.append([y1, x1, y1 + h - 1, x1 + w - 1])
    if gt_bboxes:
        gt_bboxes = np.array(gt_bboxes, dtype=np.float32)
    else:
        gt_bboxes = np.zeros((0, 4), dtype=np.float32)
    assert gt_bboxes.shape == (2, 4), gt_bboxes.shape
    assert gt_bboxes.dtype == np.float32, gt_bboxes.dtype
    consume(gt_bboxes)


path = os.path.join(tempfile.mkdtemp(), "instances.json")
with open(path, "w") as f:
    json.dump(
        {
            "images": [{"id": 1, "width": 64, "height": 48, "file_name": "a.jpg"}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [1.0, 2.0, 10.0, 20.0],
                    "area": 200.0,
                    "iscrowd": 0,
                },
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [3.0, 4.0, 5.0, 6.0],
                    "area": 30.0,
                    "iscrowd": 0,
                },
            ],
            "categories": [{"id": 1, "name": "a"}],
        },
        f,
    )
coco = COCO(path)
parse(coco.loadAnns(coco.getAnnIds(imgIds=coco.getImgIds()[0])))
