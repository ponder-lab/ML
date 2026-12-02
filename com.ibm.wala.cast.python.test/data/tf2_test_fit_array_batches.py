# Test https://github.com/wala/ML/issues/1360: `fit`, `evaluate` and `predict` on an array slice it
# into batches of `batch_size` rows along its first axis, the last holding the remainder, and call
# the model on each batch, never on the whole array. `batch_size` defaults to 32, as it does when
# given as `None`.
import os

import numpy as np
import tensorflow as tf


def consume_divisible(inputs):
    assert inputs.shape == (100, 784) and inputs.dtype == tf.float32


def consume_remainder(inputs):
    assert inputs.shape[1:] == (784,) and inputs.dtype == tf.float32


def consume_short(inputs):
    assert inputs.shape[1:] == (784,) and inputs.dtype == tf.float32


def consume_default(inputs):
    assert inputs.shape == (32, 784) and inputs.dtype == tf.float32


def consume_none(inputs):
    assert inputs.shape == (32, 784) and inputs.dtype == tf.float32


def consume_positional(inputs):
    assert inputs.shape == (100, 784) and inputs.dtype == tf.float32


def consume_unreadable(inputs):
    assert inputs.shape[1:] == (784,) and inputs.dtype == tf.float32


def consume_unknown_rows(inputs):
    assert inputs.shape[1:] == (784,) and inputs.dtype == tf.float32


def consume_evaluated(inputs):
    assert inputs.shape == (100, 784) and inputs.dtype == tf.float32


def consume_predicted(inputs):
    assert inputs.shape == (100, 784) and inputs.dtype == tf.float32


def consume_predict_data(data):
    assert data.shape == (100, 784) and data.dtype == tf.float32


def consume_untargeted_data(data):
    assert data.shape == (100, 784) and data.dtype == tf.float32


def consume_none_targets_data(data):
    assert data.shape == (100, 784) and data.dtype == tf.float32


def consume_multi_input_data(data):
    assert isinstance(data, tuple)


def consume_validation_split(inputs):
    assert inputs.shape[1:] == (784,) and inputs.dtype == tf.float32


def consume_steps(inputs):
    assert inputs.shape[1:] == (784,) and inputs.dtype == tf.float32


def consume_predict_steps(inputs):
    assert inputs.shape[1:] == (784,) and inputs.dtype == tf.float32


def consume_data_row(row):
    assert row.shape == (784,) and row.dtype == tf.float32


def consume_none_steps(inputs):
    assert inputs.shape[1:] == (784,) and inputs.dtype == tf.float32


def consume_zero_split(inputs):
    assert inputs.shape == (100, 784) and inputs.dtype == tf.float32


def consume_targets(y):
    assert y.shape == (100,) and y.dtype == tf.int64


class Divisible(tf.keras.Model):
    def call(self, inputs):
        consume_divisible(inputs)
        return tf.reduce_sum(inputs, axis=1)


class Remainder(tf.keras.Model):
    def call(self, inputs):
        consume_remainder(inputs)
        return tf.reduce_sum(inputs, axis=1)


class Short(tf.keras.Model):
    def call(self, inputs):
        consume_short(inputs)
        return tf.reduce_sum(inputs, axis=1)


class Default(tf.keras.Model):
    def call(self, inputs):
        consume_default(inputs)
        return tf.reduce_sum(inputs, axis=1)


class NoneSize(tf.keras.Model):
    def call(self, inputs):
        consume_none(inputs)
        return tf.reduce_sum(inputs, axis=1)


class Positional(tf.keras.Model):
    def call(self, inputs):
        consume_positional(inputs)
        return tf.reduce_sum(inputs, axis=1)


class Unreadable(tf.keras.Model):
    def call(self, inputs):
        consume_unreadable(inputs)
        return tf.reduce_sum(inputs, axis=1)


class UnknownRows(tf.keras.Model):
    def call(self, inputs):
        consume_unknown_rows(inputs)
        return tf.reduce_sum(inputs, axis=1)


class Evaluated(tf.keras.Model):
    def call(self, inputs):
        consume_evaluated(inputs)
        return tf.reduce_sum(inputs, axis=1)


class Predicted(tf.keras.Model):
    def call(self, inputs):
        consume_predicted(inputs)
        return tf.reduce_sum(inputs, axis=1)


class PredictData(tf.keras.Model):
    def call(self, inputs):
        return tf.reduce_sum(inputs, axis=1)

    def predict_step(self, data):
        consume_predict_data(data)
        return self(data)


class Untargeted(tf.keras.Model):
    def call(self, inputs):
        return tf.reduce_sum(inputs, axis=1)

    def train_step(self, data):
        consume_untargeted_data(data)
        self(data, training=True)
        return {}


class NoneTargets(tf.keras.Model):
    def call(self, inputs):
        return tf.reduce_sum(inputs, axis=1)

    def train_step(self, data):
        consume_none_targets_data(data)
        self(data, training=True)
        return {}


class MultiInputData(tf.keras.Model):
    def call(self, inputs):
        a, b = inputs
        return tf.reduce_sum(a, axis=1) + tf.reduce_sum(b, axis=1)

    def predict_step(self, data):
        consume_multi_input_data(data)
        return {}


class ValidationSplit(tf.keras.Model):
    def call(self, inputs):
        consume_validation_split(inputs)
        return tf.reduce_sum(inputs, axis=1)


class Steps(tf.keras.Model):
    def call(self, inputs):
        consume_steps(inputs)
        return tf.reduce_sum(inputs, axis=1)


class PredictSteps(tf.keras.Model):
    def call(self, inputs):
        consume_predict_steps(inputs)
        return tf.reduce_sum(inputs, axis=1)


class DataRow(tf.keras.Model):
    def call(self, inputs):
        return tf.reduce_sum(inputs, axis=1)

    def predict_step(self, data):
        consume_data_row(data[0])
        return self(data)


class NoneSteps(tf.keras.Model):
    def call(self, inputs):
        consume_none_steps(inputs)
        return tf.reduce_sum(inputs, axis=1)


class ZeroSplit(tf.keras.Model):
    def call(self, inputs):
        consume_zero_split(inputs)
        return tf.reduce_sum(inputs, axis=1)


class Targets(tf.keras.Model):
    def call(self, inputs):
        return tf.reduce_sum(inputs, axis=1)

    def train_step(self, data):
        x, y = data
        consume_targets(y)
        self(x, training=True)
        return {}


x600 = np.zeros((600, 784), dtype=np.float32)
y600 = np.zeros((600,), dtype=np.int64)
x650 = np.zeros((650, 784), dtype=np.float32)
y650 = np.zeros((650,), dtype=np.int64)
x50 = np.zeros((50, 784), dtype=np.float32)
y50 = np.zeros((50,), dtype=np.int64)
x640 = np.zeros((640, 784), dtype=np.float32)
y640 = np.zeros((640,), dtype=np.int64)

divisible = Divisible()
divisible.compile(optimizer="sgd", loss="mse")
divisible.fit(x600, y600, batch_size=100, epochs=1, verbose=0)

remainder = Remainder()
remainder.compile(optimizer="sgd", loss="mse")
remainder.fit(x650, y650, batch_size=100, epochs=1, verbose=0)

short = Short()
short.compile(optimizer="sgd", loss="mse")
short.fit(x50, y50, batch_size=100, epochs=1, verbose=0)

default = Default()
default.compile(optimizer="sgd", loss="mse")
default.fit(x640, y640, epochs=1, verbose=0)

none_size = NoneSize()
none_size.compile(optimizer="sgd", loss="mse")
none_size.fit(x640, y640, batch_size=None, epochs=1, verbose=0)

positional = Positional()
positional.compile(optimizer="sgd", loss="mse")
positional.fit(x600, y600, 100, epochs=1, verbose=0)

unreadable = Unreadable()
unreadable.compile(optimizer="sgd", loss="mse")
unreadable.fit(
    x600,
    y600,
    batch_size=int(os.environ.get("ML_1360_BATCH_SIZE", "100")),
    epochs=1,
    verbose=0,
)

rows = int(os.environ.get("ML_1360_ROWS", "650"))
unknown_rows = UnknownRows()
unknown_rows.compile(optimizer="sgd", loss="mse")
unknown_rows.fit(
    np.zeros((rows, 784), dtype=np.float32),
    np.zeros((rows,), dtype=np.int64),
    batch_size=100,
    epochs=1,
    verbose=0,
)

evaluated = Evaluated()
evaluated.compile(optimizer="sgd", loss="mse")
evaluated.evaluate(x600, y600, batch_size=100, verbose=0)

predicted = Predicted()
predicted.predict(x600, 100, verbose=0)

targets = Targets()
targets.compile(optimizer="sgd", loss="mse")
targets.fit(x600, y600, batch_size=100, epochs=1, verbose=0)

predict_data = PredictData()
predict_data.predict(x600, batch_size=100, verbose=0)

untargeted = Untargeted()
untargeted.compile(optimizer="sgd", loss="mse")
untargeted.fit(x600, batch_size=100, epochs=1, verbose=0)

none_targets = NoneTargets()
none_targets.compile(optimizer="sgd", loss="mse")
none_targets.fit(x600, None, batch_size=100, epochs=1, verbose=0)

multi_input_data = MultiInputData()
multi_input_data.predict((x600, x600), batch_size=100, verbose=0)

validation_split = ValidationSplit()
validation_split.compile(optimizer="sgd", loss="mse")
validation_split.fit(
    x600, y600, batch_size=100, validation_split=0.25, epochs=1, verbose=0
)

steps = Steps()
steps.compile(optimizer="sgd", loss="mse")
steps.fit(x600, y600, steps_per_epoch=6, epochs=1, verbose=0)

predict_steps = PredictSteps()
predict_steps.predict(x600, steps=6, verbose=0)

data_row = DataRow()
data_row.predict(x600, batch_size=100, verbose=0)

none_steps = NoneSteps()
none_steps.compile(optimizer="sgd", loss="mse")
none_steps.fit(x600, y600, steps_per_epoch=None, epochs=1, verbose=0)

zero_split = ZeroSplit()
zero_split.compile(optimizer="sgd", loss="mse")
zero_split.fit(x600, y600, batch_size=100, validation_split=0.0, epochs=1, verbose=0)
