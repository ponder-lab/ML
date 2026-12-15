# Test: `get_tensor(index)` reads the interpreter's tensors and returns a copy, an ndarray whose shape and dtype the model fixes (wala/ML#1489).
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


def read_output(interpreter):
    index = interpreter.get_output_details()[0]["index"]
    output = interpreter.get_tensor(index)
    assert output.shape == (1, 2)
    assert output.dtype == np.float32
    consume(output)


read_output(make_interpreter())
