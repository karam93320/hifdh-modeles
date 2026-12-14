# Modèles de reconnaissance pour Hifdh

Ce dépôt ne contient que les fichiers que l'appli Hifdh télécharge pour le mode écoute (release `v1`).

- `model.int8.onnx`, `tokens.txt` : modèle arabe FastConformer de NVIDIA,
  [stt_ar_fastconformer_hybrid_large_pcd_v1.0](https://huggingface.co/nvidia/stt_ar_fastconformer_hybrid_large_pcd_v1.0),
  licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Branche CTC exportée en ONNX pour
  [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) et quantifiée en int8 (couches MatMul seulement). Poids non réentraînés.
- `silero_vad.onnx` : [Silero VAD](https://github.com/snakers4/silero-vad), licence MIT, tel que distribué par sherpa-onnx.

Les fichiers sont produits par le workflow `.github/workflows/model.yml` (conversion avec NeMo, essai sur quelques versets récités, publication dans la release `v1`).
