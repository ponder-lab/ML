# A 3D convolution of an input whose rank is not 5 fails (wala/ML#1392). It runs traced, where it
# raises `ValueError`, as the 2D one must.
import tensorflow as tf


@tf.function
def conv3d_rank4():
    # TODO: wala/ML#1396; the convolution check reports nothing, so no error is expected here yet,
    # where a convolution error is once the check reads the input again.
    return tf.nn.conv3d(
        tf.ones([4, 4, 4, 1]), tf.ones([2, 2, 2, 1, 1]), [1, 1, 1, 1, 1], "VALID"
    )


try:
    conv3d_rank4()
except ValueError:
    pass
else:
    raise AssertionError("A 3D convolution of a rank-4 input must fail.")
