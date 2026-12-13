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


# As `tf2_test_build_contract_appended.py`, the contract leaving the batch axis `None`
# (wala/ML#1358). The declared `None` fixes no size, so the batch axis stays unresolved and the
# declared sequence length is supplied.
class StackedInput(tf.keras.Model):
    def call(self, inputs, training=None):
        input_ids, token_type_ids, input_mask = tf.split(inputs, 3, 0)
        input_ids = tf.cast(tf.squeeze(input_ids, axis=0), tf.int32)
        return input_ids


batch_size = 8
maxlen = 100

model = StackedInput()
model.build(input_shape=(3, None, maxlen))

X = load(batch_size, maxlen)
token_type_id = load(batch_size, maxlen)
input_mask = load(batch_size, maxlen)

predict = model([X, token_type_id, input_mask])

assert predict.shape == (batch_size, maxlen)
assert predict.dtype == tf.int32

consume(predict)
