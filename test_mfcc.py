import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

# Télécharge un fichier audio de test fourni par librosa
audio_path = librosa.example('trumpet')
y, sr = librosa.load(audio_path, sr=16000)

# Extraction des MFCC (40 coefficients)
mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)

print(f"Signal audio chargé : {len(y)} samples à {sr} Hz")
print(f"Durée : {len(y)/sr:.2f} secondes")
print(f"Shape MFCC : {mfcc.shape}  → {mfcc.shape[0]} coefficients × {mfcc.shape[1]} frames")
print(f"Exemple de valeurs MFCC (première frame) :\n{mfcc[:5, 0].round(2)}")

# Visualisation
plt.figure(figsize=(12, 4))
librosa.display.specshow(mfcc, x_axis='time', sr=sr)
plt.colorbar(format='%+2.0f')
plt.title('MFCC — Empreinte vocale')
plt.tight_layout()
plt.savefig('mfcc_test.png')
plt.show()
print("\nImage sauvegardée : mfcc_test.png")