"""Audio helpers + log-mel spectrogram in plain numpy.

The same code is used for training and for inference (demo / speed test).
"""
import numpy as np
from math import gcd
from scipy.io import wavfile
from scipy.signal import resample_poly

SR = 16000
WIN_S = 1.0              # the model hears the last 1 s (best on validation among 0.5/1/2/4 s, see ablation.py)
WIN = int(SR * WIN_S)    # 16000 samples
N_FFT = 512
FRAME = 400              # 25 ms
HOP = 160                # 10 ms
N_MELS = 64


def load_audio(path):
    """Read a wav file -> mono float32 at 16 kHz, values in [-1, 1]."""
    sr, audio = wavfile.read(path)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.dtype == np.int16:
        audio = audio / 32768.0
    audio = audio.astype(np.float32)
    if sr != SR:
        g = gcd(sr, SR)
        audio = resample_poly(audio, SR // g, sr // g).astype(np.float32)
    return audio


def last_window(audio, end, n=WIN):
    """The n samples just before sample `end`, with zeros on the left if the clip is shorter."""
    x = audio[max(0, end - n):end]
    if len(x) < n:
        x = np.concatenate([np.zeros(n - len(x), dtype=np.float32), x])
    return x


def n_frames(seconds):
    """How many 10 ms frames log_mel gives for this many seconds of audio."""
    return 1 + (int(SR * seconds) - FRAME) // HOP


def hz_to_mel(f):
    return 2595 * np.log10(1 + f / 700)


def mel_to_hz(m):
    return 700 * (10 ** (m / 2595) - 1)


def mel_filterbank():
    """(N_MELS, N_FFT//2+1) matrix of triangle filters, evenly spaced on the mel scale.
    Low frequencies get narrow filters, high frequencies wide ones (like the human ear)."""
    mels = np.linspace(hz_to_mel(0), hz_to_mel(SR / 2), N_MELS + 2)
    bins = np.floor((N_FFT + 1) * mel_to_hz(mels) / SR).astype(int)
    fb = np.zeros((N_MELS, N_FFT // 2 + 1))
    for m in range(1, N_MELS + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(left, center):
            fb[m - 1, k] = (k - left) / (center - left)
        for k in range(center, right):
            fb[m - 1, k] = (right - k) / (right - center)
    return fb


MEL_FB = mel_filterbank()
HANN = np.hanning(FRAME)


def log_mel(audio):
    """Audio window -> log-mel image of shape (64 mels, frames). 1 s (16000 samples) -> (64, 98)."""
    n = 1 + (len(audio) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    frames = audio[idx] * HANN                           # cut into 25 ms frames, smooth the edges
    power = np.abs(np.fft.rfft(frames, n=N_FFT)) ** 2    # energy of each frequency
    mel = power @ MEL_FB.T                               # group frequencies into 64 mel bands
    return np.log(mel + 1e-6).T.astype(np.float32)       # log = loudness like we hear it
