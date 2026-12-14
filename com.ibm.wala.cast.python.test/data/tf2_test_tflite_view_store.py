# Test: A store into a slice of the array `tensor(index)()` returns writes the interpreter's tensors (wala/ML#1489).
import numpy as np
import tensorflow as tf


def make_interpreter():
    model = tf.keras.Sequential([tf.keras.layers.Dense(2, input_shape=(3,))])
    content = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    interpreter = tf.lite.Interpreter(model_content=content)
    interpreter.allocate_tensors()
    return interpreter


def fill_input(interpreter, value):
    index = interpreter.get_input_details()[0]["index"]
    view = interpreter.tensor(index)()
    view[:, :] = value


fill_input(make_interpreter(), np.ones((1, 3), dtype=np.float32))
