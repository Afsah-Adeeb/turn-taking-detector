"""Simple energy-based VAD (Voice Activity Detection).

Finds where someone is speaking by looking at loudness.
Good enough for clean read speech (audiobooks).
"""
import numpy as np

SR = 16000
FRAME = 400   # 25 ms window
HOP = 160     # 10 ms step -> one loudness value every 10 ms


def frame_db(audio):
    """Loudness in dB of each 25 ms frame, one value every 10 ms."""
    n = 1 + (len(audio) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    power = np.mean(audio[idx] ** 2, axis=1)
    return 10 * np.log10(power + 1e-10)


def speech_segments(audio, drop_db=20, min_gap_ms=200, min_speech_ms=60):
    """Return speech parts as a list of (start_s, end_s).

    - A frame is speech if it is within `drop_db` dB of the loud part of the clip.
      20 dB was picked on 400 sentences: detected pauses matched the commas best
      (Spearman 0.72 vs 0.54 at 35 dB, where breaths in pauses counted as speech).
    - Silences shorter than `min_gap_ms` count as speech (e.g. the tiny gap inside 'p' or 't').
    - Speech bits shorter than `min_speech_ms` are dropped (clicks).
    """
    db = frame_db(audio)
    is_speech = db > np.percentile(db, 95) - drop_db

    # 1. Runs of speech frames -> [start_frame, end_frame)
    runs = []
    start = None
    for i in range(len(is_speech)):
        if is_speech[i] and start is None:
            start = i
        if not is_speech[i] and start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(is_speech)])

    # 2. Join runs separated by a short silence
    joined = []
    for run in runs:
        if joined and (run[0] - joined[-1][1]) * 10 < min_gap_ms:
            joined[-1][1] = run[1]
        else:
            joined.append(run)

    # 3. Drop very short bits, convert frames -> seconds
    segments = []
    for a, b in joined:
        if (b - a) * 10 >= min_speech_ms:
            segments.append((a * HOP / SR, b * HOP / SR))
    return segments
