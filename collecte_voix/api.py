from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import torch
import torchaudio
import soundfile as sf
import numpy as np
import sqlite3
import io
import os
from speechbrain.inference.speaker import SpeakerRecognition

# ── Initialisation ──
app = FastAPI(title="VoiceAuth Kinyarwanda API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Chargement du modèle ECAPA-TDNN...")
verification = SpeakerRecognition.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/ecapa"
)
print("Modèle chargé !")

THRESHOLD = 0.25

# ── Base de données ──
def init_db():
    conn = sqlite3.connect("voiceprints.db")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS voiceprints (
            user_id TEXT PRIMARY KEY,
            embedding BLOB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ── Fonctions utilitaires ──
def load_audio_bytes(audio_bytes: bytes):
    data, sr = sf.read(io.BytesIO(audio_bytes), dtype='float32')
    if data.ndim > 1:
        data = data.mean(axis=1)
    signal = torch.tensor(data)
    if sr != 16000:
        signal = torchaudio.functional.resample(signal, sr, 16000)
    return signal

def get_embedding(signal: torch.Tensor):
    emb = verification.encode_batch(signal.unsqueeze(0))
    return emb.squeeze().detach().numpy()

def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# ── Endpoints ──
@app.get("/")
def root():
    return {
        "name": "VoiceAuth Kinyarwanda API",
        "version": "1.0.0",
        "endpoints": ["/enroll", "/verify", "/health"]
    }

@app.get("/health")
def health():
    return {"status": "online", "model": "ECAPA-TDNN", "language": "kinyarwanda"}

@app.post("/enroll")
async def enroll(
    user_id: str = Form(...),
    audio: UploadFile = File(...)
):
    try:
        audio_bytes = await audio.read()
        signal = load_audio_bytes(audio_bytes)
        embedding = get_embedding(signal)

        conn = sqlite3.connect("voiceprints.db")
        conn.execute(
            "INSERT OR REPLACE INTO voiceprints (user_id, embedding) VALUES (?, ?)",
            (user_id, embedding.tobytes())
        )
        conn.commit()
        conn.close()

        return {
            "success": True,
            "message": f"Voice enrolled for user '{user_id}'",
            "user_id": user_id,
            "duration_sec": round(len(signal) / 16000, 2)
        }
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.post("/verify")
async def verify(
    user_id: str = Form(...),
    audio: UploadFile = File(...)
):
    try:
        # Récupérer l'embedding stocké
        conn = sqlite3.connect("voiceprints.db")
        row = conn.execute(
            "SELECT embedding FROM voiceprints WHERE user_id = ?",
            (user_id,)
        ).fetchone()
        conn.close()

        if not row:
            return {
                "success": False,
                "error": f"User '{user_id}' not enrolled yet"
            }

        stored_emb = np.frombuffer(row[0], dtype=np.float32)

        # Extraire l'embedding du nouvel audio
        audio_bytes = await audio.read()
        signal = load_audio_bytes(audio_bytes)
        new_emb = get_embedding(signal)

        # Calculer la similarité
        score = cosine_similarity(stored_emb, new_emb)
        verified = score >= THRESHOLD

        return {
            "success": True,
            "user_id": user_id,
            "verified": verified,
            "score": round(score, 4),
            "threshold": THRESHOLD,
            "decision": "ACCEPTED" if verified else "REJECTED"
        }
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.get("/users")
def list_users():
    conn = sqlite3.connect("voiceprints.db")
    rows = conn.execute("SELECT user_id, created_at FROM voiceprints").fetchall()
    conn.close()
    return {"users": [{"user_id": r[0], "enrolled_at": r[1]} for r in rows]}