# Test: The array `tensor(index)()` returns, whose shape and dtype the model fixes (wala/ML#1489).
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


def read_input(interpreter):
    index = interpreter.get_input_details()[0]["index"]
    view = interpreter.tensor(index)()
    assert view.shape == (1, 3)
    assert view.dtype == np.float32
    consume(view)


read_input(make_interpreter())
