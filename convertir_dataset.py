from pydub import AudioSegment
import os

dossier = "dataset/speaker_01"
convertis = 0
erreurs = 0

for fichier in os.listdir(dossier):
    if fichier.endswith(".webm") or fichier.endswith(".wav.webm"):
        chemin_entree = os.path.join(dossier, fichier)
        
        # Nouveau nom propre sans double extension
        nom_propre = fichier.replace(".wav.webm", "").replace(".webm", "")
        chemin_sortie = os.path.join(dossier, nom_propre + ".wav")
        
        try:
            audio = AudioSegment.from_file(chemin_entree)
            audio = audio.set_frame_rate(16000).set_channels(1)
            audio.export(chemin_sortie, format="wav")
            os.remove(chemin_entree)  # supprimer l'original webm
            print(f"✅ {nom_propre}.wav")
            convertis += 1
        except Exception as e:
            print(f"❌ Erreur sur {fichier} : {e}")
            erreurs += 1

print(f"\nTerminé : {convertis} convertis, {erreurs} erreurs")