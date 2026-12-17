"""Đặc trưng log-mel tính bằng NumPy (không cần librosa) - dùng giống nhau khi huấn luyện và kiểm thử."""
import numpy as np
import config as C


def hz_to_mel(f):
    return 2595 * np.log10(1 + f / 700)


def mel_to_hz(m):
    return 700 * (10 ** (m / 2595) - 1)


def mel_filterbank(n_mels=C.N_MELS, nfft=C.NFFT, fs=C.FS, fmin=C.FMIN, fmax=C.FMAX):
    m = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(m)
    bins = np.fft.rfftfreq(nfft, 1 / fs)
    fb = np.zeros((n_mels, len(bins)))
    for i in range(n_mels):
        lo, ce, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (bins - lo) / (ce - lo)
        dn = (hi - bins) / (hi - ce)
        fb[i] = np.maximum(0, np.minimum(up, dn))
    return fb


_FB = mel_filterbank()
_WIN = np.hanning(C.WIN + 1)[:-1]


def logmel(x):
    """x: tín hiệu 1 chiều dài CLIP -> ma trận (số khung, N_MELS)."""
    n = 1 + (len(x) - C.WIN) // C.HOP
    idx = np.arange(C.WIN)[None, :] + C.HOP * np.arange(n)[:, None]
    frames = x[idx] * _WIN
    P = np.abs(np.fft.rfft(frames, C.NFFT)) ** 2
    return np.log(P @ _FB.T + 1e-6).astype(np.float32)


def batch_logmel(X):
    return np.stack([logmel(x) for x in X])
