"""Convertit le modèle arabe FastConformer de NVIDIA (CC BY 4.0, entraîné entre autres
sur 390 h de récitation EveryAyah) en ONNX pour sherpa-onnx (branche CTC, int8).

Sortie : out/model.int8.onnx, out/tokens.txt
"""
import os

import nemo.collections.asr as nemo_asr
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic

NAME = os.environ.get("MODEL_NAME", "nvidia/stt_ar_fastconformer_hybrid_large_pcd_v1.0")
os.makedirs("out", exist_ok=True)

# HF_FILE : fichier .nemo dans le dépôt NAME (modèles publiés sans nom NeMo, ex. mohammed/fastconformer-quran-ar)
HF_FILE = os.environ.get("HF_FILE", "")
if HF_FILE:
    from huggingface_hub import hf_hub_download
    m = nemo_asr.models.ASRModel.restore_from(hf_hub_download(NAME, HF_FILE), map_location="cpu")
else:
    m = nemo_asr.models.ASRModel.from_pretrained(NAME, map_location="cpu")
m.eval()
m.preprocessor.featurizer.dither = 0.0
m.preprocessor.featurizer.pad_to = 0

if hasattr(m, "ctc_decoder"):
    vocab = list(m.ctc_decoder.vocabulary)
    m.change_decoding_strategy(decoder_type="ctc")
    m.set_export_config({"decoder_type": "ctc"})
else:
    vocab = list(m.decoder.vocabulary)

with open("out/tokens.txt", "w", encoding="utf-8") as f:
    for i, s in enumerate(vocab):
        f.write(f"{s} {i}\n")
    f.write(f"<blk> {len(vocab)}\n")

m.export("model.onnx")

model = onnx.load("model.onnx")
while len(model.metadata_props):
    model.metadata_props.pop()
meta = {
    "vocab_size": len(vocab) + 1,
    "normalize_type": m.cfg.preprocessor.normalize,
    "subsampling_factor": m.cfg.encoder.subsampling_factor,
    "model_type": "EncDecCTCModelBPE",
    "version": "1",
    "model_author": "NeMo",
    "url": f"https://huggingface.co/{NAME}",
    "license": os.environ.get("MODEL_LICENSE", "CC BY 4.0"),
}
for k, v in meta.items():
    p = model.metadata_props.add()
    p.key, p.value = k, str(v)
onnx.save(model, "model.onnx")
print("metadata", meta)
for i in model.graph.input:
    print("input", i.name)
for o in model.graph.output:
    print("output", o.name)

# Seules les MatMul sont quantifiées : certains onnxruntime Android n'ont pas ConvInteger.
quantize_dynamic(
    model_input="model.onnx",
    model_output="out/model.int8.onnx",
    op_types_to_quantize=["MatMul"],
    weight_type=QuantType.QInt8,
)
print("taille int8", os.path.getsize("out/model.int8.onnx"))
