import time
import shutil
import subprocess
import os
from pathlib import Path
import numpy as np
import sounddevice as sd

from piper import PiperVoice


def throttled_tts(text, speak_every_n=40, wpm=175, voice="en"):
    """
    Throttled TTS with priority:
        1. Piper (neural, best quality)
        2. flite
        3. espeak-ng / espeak

    Piper model expected at:
        model/piper-tts/en_US-lessac-medium.onnx
    """

    # -------------------------------------------------
    # One-time init
    # -------------------------------------------------
    if not hasattr(throttled_tts, "initialized"):
        throttled_tts.initialized = True
        throttled_tts.last_text = ""
        throttled_tts.last_speak_time = 0
        throttled_tts.min_cooldown = 3.6
        throttled_tts.engine_choice = None
        throttled_tts.voice = None

        # prevent espeak path weirdness
        os.environ.setdefault("ESPEAK_DATA_PATH", "/usr/share/espeak-ng-data")

    # -------------------------------------------------
    # Filtering
    # -------------------------------------------------
    text = str(text).strip()
    if not text or text == "None":
        return

    if text == "UP":
        text = "up"
    if text == "GRASP IT":
        return

    current_time = time.time()
    time_since_last = current_time - throttled_tts.last_speak_time

    should_speak = False
    is_priority = "mode" in text

    if text != throttled_tts.last_text:
        if is_priority or time_since_last > throttled_tts.min_cooldown:
            should_speak = True
    else:
        repeat_interval = max(3.0, speak_every_n / 10.0)
        if time_since_last > repeat_interval:
            should_speak = True

    if not should_speak:
        return

    # -------------------------------------------------
    # Engine detection (once)
    # -------------------------------------------------
    if throttled_tts.engine_choice is None:

        # --- Try Piper first ---
        try:
            base = Path(__file__).resolve().parent.parent
            model_path = base / "model" / "piper-tts" / "en_US-lessac-medium.onnx"

            throttled_tts.voice = PiperVoice.load(str(model_path))
            throttled_tts.engine_choice = "piper"
            print("[TTS INFO] Using Piper (neural)")

        except Exception as e:
            print(f"[TTS INFO] Piper unavailable: {e}")

            if shutil.which("flite"):
                throttled_tts.engine_choice = "flite"
                print("[TTS INFO] Using flite")

            else:
                throttled_tts.engine_choice = "espeak"
                print("[TTS INFO] Using espeak")

    # -------------------------------------------------
    # Speak
    # -------------------------------------------------
    throttled_tts.last_text = text
    throttled_tts.last_speak_time = current_time

    engine = throttled_tts.engine_choice

    try:
        # =========================
        # PIPER (fast, in-memory)
        # =========================
        if engine == "piper":

            chunks = list(throttled_tts.voice.synthesize(text))
            audio = np.concatenate([c.audio_float_array for c in chunks])
            sr = chunks[0].sample_rate

            # non-blocking so your main loop never stalls
            sd.play(audio, sr, blocking=False)

        # =========================
        # FLITE
        # =========================
        elif engine == "flite":
            subprocess.Popen(
                ["flite", "-voice", "slt", "-t", text],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        # =========================
        # ESPEAK fallback
        # =========================
        else:
            subprocess.Popen(
                ["espeak-ng", "-s", str(wpm), "-v", voice, text],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    except Exception as e:
        print(f"[TTS ERROR] FAILED: {e}")
