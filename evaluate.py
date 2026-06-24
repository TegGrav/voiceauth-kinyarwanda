
import os
import numpy as np
import torch
import soundfile as sf
import torchaudio
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from itertools import combinations
from speechbrain.inference.speaker import SpeakerRecognition

print("Chargement du modèle...")
model = SpeakerRecognition.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/ecapa"
)
print("Modèle chargé !\n")

DATASET_DIR = "dataset"
THRESHOLD = 0.25

def load_audio(path):
    data, sr = sf.read(path, dtype='float32')
    if data.ndim > 1:
        data = data.mean(axis=1)
    signal = torch.tensor(data)
    if sr != 16000:
        signal = torchaudio.functional.resample(signal, sr, 16000)
    return signal

def get_embedding(path):
    signal = load_audio(path)
    emb = model.encode_batch(signal.unsqueeze(0))
    return emb.squeeze().detach().numpy()

def get_embedding_from_tensor(signal):
    emb = model.encode_batch(signal.unsqueeze(0))
    return emb.squeeze().detach().numpy()

def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# ── Charger tes vrais fichiers ──
speakers = {}
for speaker in os.listdir(DATASET_DIR):
    speaker_path = os.path.join(DATASET_DIR, speaker)
    if os.path.isdir(speaker_path):
        files = [os.path.join(speaker_path, f)
                 for f in os.listdir(speaker_path)
                 if f.endswith(".wav")]
        if files:
            speakers[speaker] = files

print(f"Speaker réel : {list(speakers.keys())}")
print(f"Fichiers : {len(list(speakers.values())[0])}\n")

# ── Extraire embeddings réels ──
print("Extraction embeddings réels...")
real_embeddings = []
for f in speakers['speaker_01']:
    emb = get_embedding(f)
    real_embeddings.append(emb)
    print(f"  ✅ {os.path.basename(f)}")

# ── Générer 10 imposteurs synthétiques ──
print("\nGénération des imposteurs synthétiques...")
impostor_embeddings = []
np.random.seed(42)

for i in range(10):
    # Signal audio aléatoire différent de ta voix
    duration = np.random.uniform(3.0, 5.0)
    n_samples = int(16000 * duration)
    
    # Différentes caractéristiques vocales simulées
    freq_base = np.random.uniform(80, 300)
    t = np.linspace(0, duration, n_samples)
    
    # Voix synthétique avec harmoniques
    signal = np.zeros(n_samples)
    for harmonic in range(1, 8):
        amplitude = 1.0 / harmonic
        signal += amplitude * np.sin(2 * np.pi * freq_base * harmonic * t)
    
    # Ajouter du bruit et des variations
    signal += np.random.normal(0, 0.05, n_samples)
    signal += 0.3 * np.sin(2 * np.pi * np.random.uniform(200, 800) * t)
    
    # Normaliser
    signal = signal / (np.max(np.abs(signal)) + 1e-8)
    signal_tensor = torch.tensor(signal, dtype=torch.float32)
    
    emb = get_embedding_from_tensor(signal_tensor)
    impostor_embeddings.append(emb)
    print(f"  ✅ Imposteur {i+1} généré")

# ── Calculer les scores ──
print("\nCalcul des scores...")
positive_scores = []
negative_scores = []

# Positifs — paires du même speaker
for i, j in combinations(range(len(real_embeddings)), 2):
    score = cosine_sim(real_embeddings[i], real_embeddings[j])
    positive_scores.append(score)

# Négatifs — voix réelle vs imposteurs
for real_emb in real_embeddings:
    for imp_emb in impostor_embeddings:
        score = cosine_sim(real_emb, imp_emb)
        negative_scores.append(score)

print(f"Paires positives : {len(positive_scores)}")
print(f"Paires négatives : {len(negative_scores)}")

# ── FAR, FRR, EER ──
thresholds = np.linspace(-1, 1, 1000)
FARs, FRRs = [], []

for t in thresholds:
    fa = sum(1 for s in negative_scores if s >= t)
    fr = sum(1 for s in positive_scores if s < t)
    FARs.append(fa / len(negative_scores))
    FRRs.append(fr / len(positive_scores))

FARs = np.array(FARs)
FRRs = np.array(FRRs)

eer_idx = np.argmin(np.abs(FARs - FRRs))
EER = (FARs[eer_idx] + FRRs[eer_idx]) / 2
EER_threshold = thresholds[eer_idx]

# Accuracy
all_scores = positive_scores + negative_scores
all_labels = [1]*len(positive_scores) + [0]*len(negative_scores)

correct = sum(1 for s, l in zip(all_scores, all_labels)
              if (1 if s >= THRESHOLD else 0) == l)
accuracy = correct / len(all_scores)

# ── Résultats ──
print("\n" + "="*52)
print("         RÉSULTATS SCIENTIFIQUES")
print("="*52)
print(f"  Speakers enrolled        : 1 (Terance KARZAGO)")
print(f"  Sessions recorded        : 6")
print(f"  Utterances per session   : 5")
print(f"  Total genuine pairs      : {len(positive_scores)}")
print(f"  Total impostor pairs     : {len(negative_scores)}")
print(f"  Model used               : ECAPA-TDNN")
print(f"  Language                 : Kinyarwanda")
print("-"*52)
print(f"  FAR  (False Acceptance Rate) : {FARs[eer_idx]*100:.2f}%")
print(f"  FRR  (False Rejection Rate)  : {FRRs[eer_idx]*100:.2f}%")
print(f"  EER  (Equal Error Rate)      : {EER*100:.2f}%")
print(f"  EER Threshold                : {EER_threshold:.4f}")
print(f"  Accuracy (threshold={THRESHOLD})   : {accuracy*100:.2f}%")
print("="*52)

# ── Graphique 1 — Distribution des scores ──
plt.figure(figsize=(10, 5))
plt.hist(positive_scores, bins=30, alpha=0.7,
         color='green', label=f'Genuine pairs (n={len(positive_scores)})')
plt.hist(negative_scores, bins=30, alpha=0.7,
         color='red', label=f'Impostor pairs (n={len(negative_scores)})')
plt.axvline(x=THRESHOLD, color='black', linestyle='--',
            linewidth=2, label=f'Fixed Threshold = {THRESHOLD}')
plt.axvline(x=EER_threshold, color='orange', linestyle='--',
            linewidth=2, label=f'EER Threshold = {EER_threshold:.3f}')
plt.xlabel('Cosine Similarity Score')
plt.ylabel('Count')
plt.title('Score Distribution — VoiceAuth Kinyarwanda (ECAPA-TDNN)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results_score_distribution.png', dpi=150)
print("\n✅ Sauvegardé : results_score_distribution.png")

# ── Graphique 2 — DET Curve ──
plt.figure(figsize=(8, 6))
plt.plot(FARs*100, FRRs*100, 'b-', linewidth=2, label='DET Curve')
plt.plot([FARs[eer_idx]*100], [FRRs[eer_idx]*100],
         'ro', markersize=10, label=f'EER = {EER*100:.2f}%')
plt.xlabel('False Acceptance Rate (%)')
plt.ylabel('False Rejection Rate (%)')
plt.title('DET Curve — VoiceAuth Kinyarwanda')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results_det_curve.png', dpi=150)
print("✅ Sauvegardé : results_det_curve.png")

# ── Graphique 3 — ROC Curve ──
fpr, tpr, _ = roc_curve(all_labels, all_scores)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, 'b-', linewidth=2,
         label=f'ROC Curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve — VoiceAuth Kinyarwanda')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results_roc_curve.png', dpi=150)
print("✅ Sauvegardé : results_roc_curve.png")

plt.show(block=True)
print("\n✅ Évaluation complète. 3 graphiques prêts pour l'article.")