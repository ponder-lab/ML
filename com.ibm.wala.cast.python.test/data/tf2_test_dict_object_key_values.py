# A class stored under a class key and read back through values() (wala/ML#1431).
import tensorflow as tf


def consume(x):
    assert x.shape == (2,)
    assert x.dtype == tf.float32


class AConfig:
    pass


class BConfig:
    pass


class ModelA:
    def __init__(self, config):
        self.config = config

    def run(self):
        consume(tf.ones([2]))


class Other:
    def __init__(self, config):
        self.config = config

    def run(self):
        pass


for model_class in {AConfig: ModelA}.values():
    model_class(config=AConfig()).run()
