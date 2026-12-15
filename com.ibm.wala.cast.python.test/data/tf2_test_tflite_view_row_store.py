# Test: A store by index into a row of the array `tensor(index)()` returns writes the interpreter's tensors (wala/ML#1489).
import numpy as np
import tensorflow as tf


def make_interpreter():
    model = tf.keras.Sequential([tf.keras.layers.Dense(2, input_shape=(3,))])
    content = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    interpreter = tf.lite.Interpreter(model_content=content)
    interpreter.allocate_tensors()
    return interpreter


def set_input_row(interpreter, value):
    index = interpreter.get_input_details()[0]["index"]
    row = interpreter.tensor(index)()[0]
    row[0] = value


set_input_row(make_interpreter(), 1.0)
