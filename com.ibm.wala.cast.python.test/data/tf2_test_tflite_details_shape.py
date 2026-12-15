# Test: The `shape` of a tensor's details, an `int32` array of one axis (wala/ML#1489).
import numpy as np
import tensorflow as tf


def make_interpreter():
    model = tf.keras.Sequential([tf.keras.layers.Dense(2, input_shape=(3,))])
    content = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    interpreter = tf.lite.Interpreter(model_content=content)
    interpreter.allocate_tensors()
    return interpreter


def consume(x):
    pass


def read_shape(interpreter):
    shape = interpreter.get_input_details()[0]["shape"]
    assert shape.shape == (2,)
    assert shape.dtype == np.int32
    consume(shape)


read_shape(make_interpreter())
