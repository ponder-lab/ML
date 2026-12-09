# `librosa.load` reads a float32 waveform of rank 1 by default (wala/ML#1434).
import os
import tempfile

import librosa
import numpy as np
import soundfile


def consume(y):
    pass


path = os.path.join(tempfile.mkdtemp(), "a.wav")
soundfile.write(path, np.zeros((1600, 2), dtype=np.float32), 16000)
y, _ = librosa.load(path, sr=16000)
assert y.ndim == 1 and y.dtype == np.float32
consume(y)
