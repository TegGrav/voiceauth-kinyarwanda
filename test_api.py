import requests

BASE = "http://127.0.0.1:8000"

# Test 1 — Enrôler ta voix
print("=== TEST ENRÔLEMENT ===")
with open("voix1.wav", "rb") as f:
    r = requests.post(f"{BASE}/enroll",
        data={"user_id": "terance"},
        files={"audio": ("voix1.wav", f, "audio/wav")}
    )
print(r.json())

# Test 2 — Vérifier avec la même voix
print("\n=== TEST VÉRIFICATION (même voix) ===")
with open("voix2.wav", "rb") as f:
    r = requests.post(f"{BASE}/verify",
        data={"user_id": "terance"},
        files={"audio": ("voix2.wav", f, "audio/wav")}
    )
print(r.json())

# Test 3 — Lister les utilisateurs enrôlés
print("\n=== UTILISATEURS ENRÔLÉS ===")
r = requests.get(f"{BASE}/users")
print(r.json())