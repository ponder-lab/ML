# Test that a program class whose base is a `CompositeTensor` class records that base, however it
# is spelled (wala/ML#1524).
import tensorflow as tf
from tensorflow.python.framework import composite_tensor
from tensorflow.python.framework import extension_type


class Wrapped(tf.experimental.ExtensionType):
    value: tf.Tensor

    def scale(self, rate):
        return self.value * rate


class Batched(tf.experimental.BatchableExtensionType):
    value: tf.Tensor


class PrivateWrapped(extension_type.ExtensionType):
    value: tf.Tensor


class PrivateBatched(extension_type.BatchableExtensionType):
    value: tf.Tensor


class Composite(composite_tensor.CompositeTensor):
    pass


class Sparse(tf.SparseTensor):
    pass


class SparseSpelled(tf.sparse.SparseTensor):
    pass


class Data(tf.data.Dataset):
    pass


class Ragged(tf.RaggedTensor):
    pass


class DataIterator(tf.data.Iterator):
    pass


class Operator(tf.linalg.LinearOperator):
    pass


class KerasLayer(tf.keras.layers.Layer):
    pass


class Plain:
    pass


first = Wrapped(tf.constant([1.0, 2.0]))
assert isinstance(first, composite_tensor.CompositeTensor)
assert isinstance(Batched(tf.constant([1.0])), composite_tensor.CompositeTensor)
assert issubclass(Data, composite_tensor.CompositeTensor)
assert issubclass(Sparse, composite_tensor.CompositeTensor)
assert issubclass(Ragged, composite_tensor.CompositeTensor)
assert issubclass(DataIterator, composite_tensor.CompositeTensor)
assert issubclass(Operator, composite_tensor.CompositeTensor)
assert isinstance(
    iter(tf.data.Dataset.from_tensor_slices([1, 2])), composite_tensor.CompositeTensor
)
assert not issubclass(KerasLayer, composite_tensor.CompositeTensor)
scaled = first.scale(2)
assert scaled.shape == (2,) and scaled.dtype == tf.float32
