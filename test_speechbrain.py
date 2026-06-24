import torch
import torchaudio
from speechbrain.inference.speaker import SpeakerRecognition

print("Chargement du modèle ECAPA-TDNN...")
verification = SpeakerRecognition.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/ecapa"
)
print("Modèle chargé !\n")

def charger_audio(chemin):
    import soundfile as sf
    import numpy as np
    data, sr = sf.read(chemin, dtype='float32')
    if data.ndim > 1:
        data = data.mean(axis=1)
    signal = torch.tensor(data)
    if sr != 16000:
        signal = torchaudio.functional.resample(signal, sr, 16000)
    return signal

# Charger les deux fichiers
audio1 = charger_audio("voix1.wav")
audio2 = charger_audio("voix2.wav")

print(f"voix1.wav chargé : {audio1.shape[0]} samples ({audio1.shape[0]/16000:.2f} sec)")
print(f"voix2.wav chargé : {audio2.shape[0]} samples ({audio2.shape[0]/16000:.2f} sec)\n")

# Extraire les embeddings
emb1 = verification.encode_batch(audio1.unsqueeze(0))
emb2 = verification.encode_batch(audio2.unsqueeze(0))

# Calculer la similarité cosinus
similarite = torch.nn.functional.cosine_similarity(emb1, emb2, dim=-1)
score = similarite.item()

# Décision avec seuil à 0.25
seuil = 0.25
decision = score >= seuil

print(f"Score de similarité : {score:.4f}")
print(f"Seuil utilisé       : {seuil}")
print(f"Décision            : {'✅ MÊME LOCUTEUR' if decision else '❌ LOCUTEURS DIFFÉRENTS'}")