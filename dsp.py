"""Các khối xử lý tín hiệu: công suất tiếng nói, trộn nhiễu theo SNR, Butterworth, phổ trừ."""
import numpy as np
from scipy import signal
import config as C


def frame_power(x, win=C.WIN, hop=C.HOP):
    """Công suất trung bình từng khung 25 ms."""
    n = 1 + max(0, len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return np.mean(x[idx] ** 2, axis=1)


def speech_power(s, drop_db=30.0):
    """Công suất tiếng nói chỉ tính trên các khung có tiếng nói:
    khung có năng lượng trong vòng drop_db dB so với khung mạnh nhất."""
    p = frame_power(s)
    thr = p.max() * 10 ** (-drop_db / 10)
    return p[p >= thr].mean()


def mix(s, noise, snr_db, rng, gain=None):
    """Trộn nhiễu cộng vào lệnh sạch s ở SNR cho trước.
    Trả về hỗn hợp và RMS nhiễu thực trong cửa sổ lệnh sau khi chống quá đỉnh.
    gain: nếu cho trước (mẫu lớp im lặng) thì dùng thẳng g này, để nhiễu có cùng mức tuyệt đối
    như ở các mẫu lệnh cùng điều kiện -> đo tỉ lệ phát nhầm lệnh khi chỉ có nhiễu nền.
      SNR = 10 log10(Ps / (g^2 Pn))  =>  g = sqrt(Ps / (Pn 10^(SNR/10)))"""
    L = C.LEAD + len(s)
    if len(noise) < L:
        raise ValueError("Đoạn nhiễu ngắn hơn cửa sổ lệnh và phần nền.")
    start = rng.integers(0, max(1, len(noise) - L))
    n = noise[start:start + L]
    Pn = np.mean(n[C.LEAD:] ** 2)
    if not np.isfinite(Pn) or Pn <= 0:
        raise ValueError("Đoạn nhiễu có công suất bằng 0 hoặc không hợp lệ.")
    if gain is None:
        Ps = speech_power(s)
        g = np.sqrt(Ps / (Pn * 10 ** (snr_db / 10)))
    else:
        g = gain / np.sqrt(Pn)            # gain = RMS nhiễu mong muốn
    y = g * n
    y[C.LEAD:] += s
    peak = np.max(np.abs(y))
    scale = C.PEAK_MAX / peak if peak > C.PEAK_MAX else 1.0
    y *= scale
    return y, g * np.sqrt(Pn) * scale


def measured_snr(s, y_full):
    """SNR đo lại sau khi trộn (dùng trong pilot để kiểm tra)."""
    y = y_full[C.LEAD:]
    k = np.dot(y, s) / np.dot(s, s)       # hệ số tỉ lệ nếu bị thu nhỏ chống cắt đỉnh
    n = y - k * s
    return 10 * np.log10(speech_power(k * s) / np.mean(n ** 2))


def butter_bandpass(lo, hi, order=C.BP_ORDER, fs=C.FS):
    hi = min(hi, 0.99 * fs / 2)
    return signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")


def bandpass(y_full, lo, hi, order=C.BP_ORDER):
    """P1: lọc nhân quả (sosfilt) như trên thiết bị thật; lọc cả đoạn nền để quá độ
    đầu bộ lọc rơi vào đoạn nền, sau đó chỉ giữ phần lệnh."""
    sos = butter_bandpass(lo, hi, order)
    return signal.sosfilt(sos, y_full)[C.LEAD:]


def spectral_subtraction(y_full, alpha=2.0, beta=0.02):
    """P2: phổ trừ công suất (Berouti 1979).
    Phổ nhiễu N(f) = trung bình |Y|^2 trên các khung nằm trọn trong đoạn nền LEAD.
    |S|^2 = max(|Y|^2 - alpha*N, beta*N), giữ pha của tín hiệu có nhiễu."""
    f, t, Y = signal.stft(y_full, fs=C.FS, window="hann", nperseg=C.WIN,
                          noverlap=C.WIN - C.HOP, nfft=C.NFFT)
    # khung m có tâm tại m*HOP; chỉ lấy các khung nằm trọn trong đoạn nền [0, LEAD)
    m_lo, m_hi = -(-C.WIN // 2 // C.HOP), (C.LEAD - C.WIN // 2) // C.HOP
    P = np.abs(Y) ** 2
    N = P[:, m_lo:m_hi + 1].mean(axis=1, keepdims=True)
    S2 = np.maximum(P - alpha * N, beta * N)
    Shat = np.sqrt(S2) * np.exp(1j * np.angle(Y))
    _, x = signal.istft(Shat, fs=C.FS, window="hann", nperseg=C.WIN,
                        noverlap=C.WIN - C.HOP, nfft=C.NFFT)
    x = np.pad(x, (0, max(0, len(y_full) - len(x))))[:len(y_full)]
    return x[C.LEAD:]


def preprocess(method, y_full, params):
    """method: 'P0' (đối chứng), 'P1' (Butterworth), 'P2' (phổ trừ)."""
    if method == "P0":
        return y_full[C.LEAD:]
    if method == "P1":
        return bandpass(y_full, *params["band"])
    if method == "P2":
        return spectral_subtraction(y_full, params["alpha"], params["beta"])
    raise ValueError(method)
