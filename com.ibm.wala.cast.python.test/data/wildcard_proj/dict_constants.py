# Helper module for wala/ML#1355: `SPECIAL` is a module-level name bound to a dict literal.
import tensorflow as tf

SPECIAL = {"x": tf.ones((2, 3))}
