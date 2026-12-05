# A generator whose Sequential model's layer list a weight-normalization helper rewrites in place,
# `layers[i] = WeightNorm(layers[i])` with `i` an index the analysis cannot read (wala/ML#1394), in
# the shape of a vocoder's generator: a reflection pad, a convolution and a consumer layer, called
# through a traced inference function after a build on a fake input.
import tensorflow as tf


class WeightNorm(tf.keras.layers.Wrapper):
    def __init__(self, layer, data_init=True, **kwargs):
        super().__init__(layer, **kwargs)
        self.data_init = data_init

    def call(self, inputs):
        return self.layer(inputs)


class ReflectionPad(tf.keras.layers.Layer):
    def __init__(self, pad, **kwargs):
        super().__init__(**kwargs)
        self.pad = pad

    def call(self, x):
        return tf.pad(x, [[0, 0], [self.pad, self.pad], [0, 0]], "REFLECT")


class Consumer(tf.keras.layers.Layer):
    def call(self, x):
        assert x.shape[-1] == 128 and x.dtype == tf.float32
        return x * 2.0


class Generator(tf.keras.Model):
    def __init__(self, is_weight_norm, **kwargs):
        super().__init__(**kwargs)
        layers = [
            ReflectionPad(3),
            tf.keras.layers.Conv1D(filters=128, kernel_size=7),
            Consumer(),
        ]
        if is_weight_norm:
            self._apply_weightnorm(layers)
        self.net = tf.keras.models.Sequential(layers)

    def call(self, mels):
        return self.inference(mels)

    @tf.function(
        input_signature=[tf.TensorSpec(shape=[None, None, 80], dtype=tf.float32)]
    )
    def inference(self, mels):
        return self.net(mels)

    def _apply_weightnorm(self, list_layers):
        for i in range(len(list_layers)):
            try:
                if "conv1d" in list_layers[i].name.lower():
                    list_layers[i] = WeightNorm(list_layers[i])
            except Exception:
                pass

    def _build(self):
        self(tf.random.uniform(shape=[1, 100, 80], dtype=tf.float32))


def main():
    generator = Generator(is_weight_norm=True)
    generator._build()


main()
