# Test: `from tflite_runtime.interpreter import Interpreter` is `tf.lite.Interpreter`, so its `invoke()` changes the interpreter's tensors (wala/ML#1489).
import tensorflow as tf

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter


def make_interpreter():
    model = tf.keras.Sequential([tf.keras.layers.Dense(2, input_shape=(3,))])
    content = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    interpreter = Interpreter(model_content=content)
    interpreter.allocate_tensors()
    return interpreter


def run(interpreter):
    interpreter.invoke()


run(make_interpreter())
