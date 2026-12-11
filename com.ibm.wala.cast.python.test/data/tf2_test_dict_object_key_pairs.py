# A class dict() of pairs stores under a class key, read back through items() (wala/ML#1431).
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


MAPPING = dict([(AConfig, ModelA), (BConfig, Other)])


def build(config):
    for config_class, model_class in MAPPING.items():
        if isinstance(config, config_class):
            return model_class(config=config)


build(AConfig()).run()
