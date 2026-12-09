# Keywords spread from a dict may supply `mono` and `dtype`, so both ranks and an unknown dtype are read (wala/ML#1434).
import os
import tempfile

import librosa
import numpy as np
import soundfile


def consume(y):
    pass


path = os.path.join(tempfile.mkdtemp(), "a.wav")
soundfile.write(path, np.zeros((1600, 2), dtype=np.float32), 16000)
options = {"mono": False, "dtype": np.float64}
y, _ = librosa.load(path, sr=16000, **options)
assert y.ndim == 2 and y.dtype == np.float64
consume(y)
