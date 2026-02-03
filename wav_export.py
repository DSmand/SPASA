"""
wav_export.py — Write mono 16-bit PCM WAV files using only the standard library.
"""

import wave, struct
import numpy as np


def export_wav(signal: np.ndarray, filepath: str, sample_rate: int = 44100):
    """
    Export a mono float64 signal (range -1 … 1) to a 16-bit PCM WAV.
    Clips and normalises if necessary.
    """
    # Normalise to [-1, 1]
    peak = np.max(np.abs(signal))
    if peak > 1.0:
        signal = signal / peak

    # Convert to 16-bit integers
    int_data = np.clip(signal * 32767, -32768, 32767).astype(np.int16)

    with wave.open(filepath, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)   # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(int_data.tobytes())
