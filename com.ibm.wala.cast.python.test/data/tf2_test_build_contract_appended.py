import tensorflow as tf


def consume(t):
    pass


def load(batch_size, maxlen):
    ids = []
    for _ in range(batch_size):
        row = []
        for _ in range(maxlen):
            row.append(0)
        ids.append(row)
    return tf.constant(ids, dtype=tf.int32)


# As `tf2_test_build_contract.py`, with each input built from a list a loop grows with `append`
# (wala/ML#1358). The inputs' shapes resolve with sizes the analysis does not compute, and the
# declared contract supplies those sizes, as a built layer checks its inputs against it.
class StackedInput(tf.keras.Model):
    def call(self, inputs, training=None):
        input_ids, token_type_ids, input_mask = tf.split(inputs, 3, 0)
        input_ids = tf.cast(tf.squeeze(input_ids, axis=0), tf.int32)
        return input_ids


batch_size = 8
maxlen = 100

model = StackedInput()
model.build(input_shape=(3, batch_size, maxlen))

X = load(batch_size, maxlen)
token_type_id = load(batch_size, maxlen)
input_mask = load(batch_size, maxlen)

predict = model([X, token_type_id, input_mask])

assert predict.shape == (batch_size, maxlen)
assert predict.dtype == tf.int32

consume(predict)
