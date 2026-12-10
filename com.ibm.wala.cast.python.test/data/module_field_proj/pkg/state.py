import tensorflow as tf

scale = tf.ones((2,))


def rescale():
    global scale
    scale = tf.zeros((3,), tf.int32)
