import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# wala/ML#1390: the Keras utility `pad_sequences` pads or truncates each sequence in NumPy and
# returns a NumPy array of shape `(len(sequences), maxlen)` followed by the sequences' trailing
# axes, of `dtype` (`int32` by default). Each result feeds its own consumer, which uses it in its
# own body.


def consume_float(x):
    assert isinstance(x, np.ndarray) and x.shape == (2, 5) and x.dtype == np.float32
    return x * 2.0


def consume_utils(x):
    assert isinstance(x, np.ndarray) and x.shape == (2, 2) and x.dtype == np.int32
    return x * 2


def consume_rank3(x):
    assert isinstance(x, np.ndarray) and x.shape == (2, 4, 7) and x.dtype == np.int32
    return x * 2


def consume_imported(x):
    assert isinstance(x, np.ndarray) and x.shape == (2, 3) and x.dtype == np.int32
    return x * 2


def consume_param(x):
    assert isinstance(x, np.ndarray) and x.shape == (2, 4) and x.dtype == np.float32
    return x * 2.0


def consume_default(x):
    assert isinstance(x, np.ndarray) and x.shape == (2, 2) and x.dtype == np.int32
    return x * 2


def consume_maxlen_param(x):
    assert isinstance(x, np.ndarray) and x.shape == (2, 3) and x.dtype == np.int32
    return x * 2


def consume_object(x):
    assert isinstance(x, np.ndarray) and x.shape == (2, 2) and x.dtype == object
    return len(x)


def consume_mixed(x):
    assert isinstance(x, np.ndarray) and x.shape == (2, 3, 7) and x.dtype == np.int32
    return x * 2


def consume_ambiguous(x):
    assert isinstance(x, np.ndarray) and x.shape == (2, 4) and x.dtype == np.int32
    return x


def consume_array(x):
    assert isinstance(x, np.ndarray) and x.shape == (4, 8) and x.dtype == np.int32
    return x * 2


def consume_array_default(x):
    assert isinstance(x, np.ndarray) and x.shape == (4, 6) and x.dtype == np.int32
    return x * 2


def consume_stored(x):
    assert isinstance(x, np.ndarray) and x.shape == (1, 4, 5) and x.dtype == np.int32
    return x * 2


def pad_stored(i):
    seqs = [np.ones((3, 7))]
    seqs[i] = np.ones((2, 5))
    return consume_stored(pad_sequences(seqs, maxlen=4))


def pad_n(seqs, n):
    return consume_maxlen_param(pad_sequences(seqs, maxlen=n))


def pad_param(wavs, max_length):
    return consume_param(
        tf.keras.preprocessing.sequence.pad_sequences(
            wavs, int(max_length), "float32", "post", "post"
        )
    )


seqs = [np.ones([3], dtype=np.float32), np.ones([4], dtype=np.float32)]
consume_float(
    tf.keras.preprocessing.sequence.pad_sequences(seqs, 5, "float32", "post", "post")
)
consume_utils(tf.keras.utils.pad_sequences([[1, 2], [3]], padding="post"))
consume_rank3(
    tf.keras.preprocessing.sequence.pad_sequences(
        [np.ones([3, 7]), np.ones([2, 7])], maxlen=4
    )
)
consume_imported(pad_sequences([[1, 2], [3]], maxlen=3))
feats = []
for n in [3, 4]:
    feats.append(np.ones([n], dtype=np.float32))
pad_param(feats, 4)
consume_default(tf.keras.preprocessing.sequence.pad_sequences([[1, 2], [3]]))
pad_n([[1, 2], [3]], int("3"))
consume_object(
    tf.keras.preprocessing.sequence.pad_sequences(
        [["a", "b"], ["c"]], dtype=object, value=""
    )
)
# One of two trailing shapes, which the analysis cannot choose between.
y = np.ones([3, 7]) if len(feats) > 1 else np.ones([3, 5])
consume_mixed(tf.keras.preprocessing.sequence.pad_sequences([y, y]))
# A sequence of one of two lengths: the result's length is the longer of it and 4, not the
# longest of every possible length.
z = np.ones([3]) if len(feats) > 1 else np.ones([5])
consume_ambiguous(tf.keras.preprocessing.sequence.pad_sequences([z, np.ones([4])]))
# A NumPy array of sequences: its first axis counts them and its second is their length.
consume_array(tf.keras.preprocessing.sequence.pad_sequences(np.ones((4, 6)), maxlen=8))
consume_array_default(tf.keras.preprocessing.sequence.pad_sequences(np.ones((4, 6))))
# A sequence stored at an index the analysis cannot name replaces the indexed one.
pad_stored(int("0"))
