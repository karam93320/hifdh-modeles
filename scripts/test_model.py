"""Essai du modèle converti sur quelques versets récités (fichiers wav 16 kHz donnés en argument)."""
import sys
import wave

import numpy as np
import sherpa_onnx

rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
    model="out/model.int8.onnx", tokens="out/tokens.txt", num_threads=2
)
for path in sys.argv[1:]:
    with wave.open(path) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    s = rec.create_stream()
    s.accept_waveform(16000, a)
    rec.decode_stream(s)
    print(path, "→", s.result.text)
