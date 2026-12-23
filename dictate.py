# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-whisper==0.4.3"]
# ///
"""Turns speech into text with Whisper, on this Mac. app.py starts it the first time you use the microphone.

Reads from stdin: a line of JSON, {"bytes": length, "languages": [codes to choose between]}, then that many bytes of
16 kHz mono 16-bit sound. Answers each with a line of JSON.
Nothing is written to disk. It quits when the app does, because stdin closes."""
import json, os, sys

out = os.fdopen(os.dup(1), "w")  # libraries may print; keep their output away from the answers
os.dup2(2, 1)

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from mlx_whisper import transcribe
from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
from mlx_whisper.tokenizer import LANGUAGES
from mlx_whisper.transcribe import ModelHolder

MODEL = {"repo_id": "mlx-community/whisper-large-v3-turbo", "revision": "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb"}


def load():
    try:
        path = snapshot_download(**MODEL, local_files_only=True)
    except Exception:
        path = snapshot_download(**MODEL)  # first use on this Mac: 1.6 GB
    ModelHolder.get_model(path, mx.float16)
    return path


def has_speech(sound):
    """Whisper makes up words when there is nothing to hear. Speech rises and falls; silence and steady noise don't."""
    if len(sound) < 4800:
        return False
    level = np.sqrt((sound[:len(sound) // 480 * 480].reshape(-1, 480) ** 2).mean(1))  # every 30 ms
    low, high = np.percentile(level, [10, 95])
    return high > .003 and high > 2 * low


def pick_language(path, sound, choices):
    """The likeliest of the user's own languages. Left alone, Whisper hears short Danish as Vietnamese."""
    choices = [c for c in choices if c in LANGUAGES]
    if len(choices) < 2:
        return choices[0] if choices else None
    model = ModelHolder.get_model(path, mx.float16)
    mel = log_mel_spectrogram(sound, n_mels=model.dims.n_mels, padding=N_SAMPLES)
    odds = model.detect_language(pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16))[1]
    return max(choices, key=odds.get)


def hear(path, pcm, choices):
    sound = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
    if not has_speech(sound):
        return ""
    text = transcribe(sound, path_or_hf_repo=path, language=pick_language(path, sound, choices),
                      condition_on_previous_text=False, verbose=None)["text"].strip()
    mx.clear_cache()
    return text


path = None
while line := sys.stdin.buffer.readline():
    ask = json.loads(line)
    pcm = sys.stdin.buffer.read(ask["bytes"])
    try:
        path = path or load()
        answer = {"text": hear(path, pcm, ask["languages"])}
    except Exception as e:
        answer = {"error": f"{type(e).__name__}: {e}"}
    print(json.dumps(answer), file=out, flush=True)
