from pathlib import Path
import numpy as np
import sounddevice as sd
from piper import PiperVoice

BASE = Path(__file__).resolve().parent.parent   # project root
model = BASE / "model" / "piper-tts" / "en_US-lessac-medium.onnx"

print("Loading model...")
voice = PiperVoice.load(str(model))

print("Synthesizing...")

chunks = list(voice.synthesize("Hello. This is live playback."))

audio = np.concatenate([c.audio_float_array for c in chunks])
sr = chunks[0].sample_rate

print(f"Playing at {sr} Hz")

sd.play(audio, sr)
sd.wait()

print("Done.")
