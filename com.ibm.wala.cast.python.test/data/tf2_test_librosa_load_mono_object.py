# A `mono` that is an object, not a constant, may be false, so both ranks are read (wala/ML#1434).
import os
import tempfile

import librosa
import numpy as np
import soundfile


def consume(y):
    pass


path = os.path.join(tempfile.mkdtemp(), "a.wav")
soundfile.write(path, np.zeros((1600, 2), dtype=np.float32), 16000)
y, _ = librosa.load(path, sr=16000, mono=np.bool_(False))
assert y.ndim == 2 and y.dtype == np.float32
consume(y)
