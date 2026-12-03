import json

import tensorflow as tf


class Featurizer:
    def __init__(self):
        index = 0
        for line in json.loads('["a", "b", "c"]'):
            if not line:
                continue
            index += 1
        self.num_classes = index + 1


def make():
    return tf.ones([1, 2])
