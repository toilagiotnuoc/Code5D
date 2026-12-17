"""Đọc WAV, đổi về mono 16 kHz, cắt/đệm về đúng độ dài."""
import warnings
import numpy as np
from math import gcd
from scipy.io import wavfile
from scipy import signal
import config as C

# file WAV do ffmpeg tạo có thêm khối thông tin phụ (LIST); scipy bỏ qua khối này và báo cảnh báo vô hại
warnings.filterwarnings("ignore", message=r"Chunk \(non-data\) not understood")


def read_wav(path, fs=C.FS):
    sr, x = wavfile.read(path)
    if x.dtype == np.int16:
        x = x / 32768.0
    elif x.dtype == np.int32:
        x = x / 2147483648.0
    elif x.dtype == np.uint8:
        x = (x - 128) / 128.0
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != fs:
        g = gcd(sr, fs)
        x = signal.resample_poly(x, fs // g, sr // g)
    return x


def fit_length(x, n=C.CLIP):
    """Cắt cửa sổ n mẫu quanh tâm năng lượng của lệnh; nếu ngắn thì đệm 0 hai bên."""
    x = x - np.mean(x)
    if len(x) <= n:
        pad = n - len(x)
        return np.pad(x, (pad // 2, pad - pad // 2)), False
    e = x ** 2
    c = int(np.sum(np.arange(len(x)) * e) / (e.sum() + 1e-12))
    start = int(np.clip(c - n // 2, 0, len(x) - n))
    return x[start:start + n], True


def to_int16(x):
    return np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16)
