"""Fiche et fichiers des modèles Coran candidats (lecture seule, sans compte)."""
from huggingface_hub import HfApi, hf_hub_download

CANDIDATS = [
    "Muno459/fastconformer-quran",
    "Muno459/fastconformer-quran-streaming",
    "Muno459/zipformer_p-quran",
    "mohammed/fastconformer-quran-ar",
    "adnanfet/khatma-model",
    "tarteel-ai/whisper-base-ar-quran",
]
api = HfApi()
for name in CANDIDATS:
    print("=" * 100)
    print(name)
    try:
        info = api.model_info(name, files_metadata=True)
        print("gated:", info.gated, "| licence:", (info.card_data or {}).get("license"), "| téléchargements:", info.downloads)
        for s in info.siblings:
            print("  ", s.rfilename, s.size)
    except Exception as e:  # noqa: BLE001
        print("infos indisponibles:", repr(e)[:300])
        continue
    try:
        path = hf_hub_download(name, "README.md")
        with open(path, encoding="utf-8") as f:
            print(f.read()[:6000])
    except Exception as e:  # noqa: BLE001
        print("fiche indisponible:", repr(e)[:300])
