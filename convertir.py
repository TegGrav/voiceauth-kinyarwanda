from pydub import AudioSegment

for nom in ["voix1", "voix2"]:
    audio = AudioSegment.from_file(f"{nom}.m4a")
    audio = audio.set_frame_rate(16000).set_channels(1)
    audio.export(f"{nom}.wav", format="wav")
    print(f"✅ {nom}.wav créé !")