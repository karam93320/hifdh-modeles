"""Essai du modèle converti sur quelques versets récités (fichiers wav 16 kHz donnés en argument)."""
import sys
import wave

import numpy as np
import sherpa_onnx

import os

# le modèle converti, et l'ancien (dossier old/) s'il est là, pour comparer sur les mêmes extraits
recs = {"nouveau": ("out/model.int8.onnx", "out/tokens.txt")}
if os.path.exists("old/model.int8.onnx"):
    recs["ancien"] = ("old/model.int8.onnx", "old/tokens.txt")
recs = {k: sherpa_onnx.OfflineRecognizer.from_nemo_ctc(model=m, tokens=t, num_threads=2) for k, (m, t) in recs.items()}
for path in sys.argv[1:]:
    with wave.open(path) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    for name, rec in recs.items():
        s = rec.create_stream()
        s.accept_waveform(16000, a)
        rec.decode_stream(s)
        print(path, name, "→", s.result.text)
