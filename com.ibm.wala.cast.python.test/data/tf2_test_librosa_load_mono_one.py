# A `mono` of one is true, so a file of several channels is mixed down to a waveform of rank 1 (wala/ML#1434).
import os
import tempfile

import librosa
import numpy as np
import soundfile


def consume(y):
    pass


path = os.path.join(tempfile.mkdtemp(), "a.wav")
soundfile.write(path, np.zeros((1600, 2), dtype=np.float32), 16000)
y, _ = librosa.load(path, sr=16000, mono=1)
assert y.ndim == 1 and y.dtype == np.float32
consume(y)
