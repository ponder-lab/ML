import json

import tensorflow as tf


class Mask:
    def __init__(self, n=1):
        self.n = n

    def augment(self, x):
        dims = x.shape.as_list()
        assert dims == [2, 3]
        return x


class Shift:
    def __init__(self, k=1):
        self.k = k

    def augment(self, x):
        return x


REGISTRY = {"mask": Mask, "shift": Shift}


def build(steps):
    methods = []
    for key, value in steps.items():
        cls = REGISTRY.get(key, None)
        if cls is None:
            raise KeyError(key)
        methods.append(cls(**value))
    return methods


class Pipeline:
    def __init__(self, section=None):
        if not section:
            section = {}
        self.methods = build(section.pop("steps", {}))

    def run(self, x):
        for m in self.methods:
            x = m.augment(x)
        return x


def load(text):
    cfg = json.loads(text)
    return Pipeline(cfg.pop("pipeline", {}))


p = load('{"pipeline": {"steps": {"mask": {"n": 2}}}}')
y = p.run(tf.ones([2, 3]))
assert y.shape == (2, 3)
assert y.dtype == tf.float32
