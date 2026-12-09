# `librosa.load` reads a waveform of its `dtype` when one is given (wala/ML#1434).
import os
import tempfile

import librosa
import numpy as np
import soundfile


def consume(y):
    pass


path = os.path.join(tempfile.mkdtemp(), "a.wav")
soundfile.write(path, np.zeros((1600, 2), dtype=np.float32), 16000)
y, _ = librosa.load(path, sr=16000, dtype=np.float64)
assert y.ndim == 1 and y.dtype == np.float64
consume(y)
