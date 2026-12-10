import sys

import tensorflow as tf


def grow_by_dict(module_name, attribute):
    sys.modules[module_name].__dict__[attribute].add(tf.keras.layers.Dense(2))
