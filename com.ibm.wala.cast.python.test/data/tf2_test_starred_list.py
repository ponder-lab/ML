# A starred list display gets no exact positions, since a list's positions can move (wala/ML#989).
import tensorflow as tf


def consume(x):
    assert x.shape == (2,)


head = (tf.ones((2,)),)
items = [*head, tf.zeros((3,), tf.int32)]
consume(items[0])
