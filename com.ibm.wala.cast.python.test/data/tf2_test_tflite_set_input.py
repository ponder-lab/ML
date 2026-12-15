# Test: A store into a slice of a row of the array `tensor(index)()` returns, `buffer[:, :] = image`, writes the interpreter's tensors (wala/ML#1489).
import numpy as np
import tensorflow as tf


def make_interpreter():
    model = tf.keras.Sequential([tf.keras.layers.Dense(2, input_shape=(4, 3))])
    content = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    interpreter = tf.lite.Interpreter(model_content=content)
    interpreter.allocate_tensors()
    return interpreter


def set_input_tensor(interpreter, image):
    index = interpreter.get_input_details()[0]["index"]
    buffer = interpreter.tensor(index)()[0]
    buffer[:, :] = image


interpreter = make_interpreter()
set_input_tensor(interpreter, np.zeros((4, 3), dtype=np.float32))
index = interpreter.get_input_details()[0]["index"]
assert (interpreter.get_tensor(index) == 0.0).all()
