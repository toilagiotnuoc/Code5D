"""Hàm dùng chung: tạo bộ kiểm thử có nhiễu, áp tiền xử lý, chuẩn hóa đặc trưng, chỉ số."""
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix
import config as C
import dsp
from features import batch_logmel


def load_split(name):
    d = np.load(C.WORK / f"{name}.npz", allow_pickle=True)
    return d["x"].astype(np.float64) / 32767, d["y"], d["speaker"]


def load_noise(name):
    d = np.load(C.WORK / f"noise_{name}.npz")
    return {k: d[k] for k in d.files}


def make_condition(X, y, noise, nz, snr, seed):
    """Trả về danh sách y_full (đoạn nền + lệnh). nz=None nghĩa là điều kiện sạch.
    Cùng seed => cùng đoạn nhiễu cho mọi phương pháp (so sánh ghép cặp)."""
    rng = np.random.default_rng(seed)
    if nz is None:
        return [np.concatenate([np.zeros(C.LEAD), x]) for x in X]
    sil = C.CLASSES.index(C.SILENCE)
    out, gains = [None] * len(X), []
    for i in np.where(y != sil)[0]:
        out[i], g = dsp.mix(X[i], noise[nz], snr, rng)
        gains.append(g)
    g_med = float(np.median(gains))          # mức nhiễu tuyệt đối điển hình của điều kiện này
    for i in np.where(y == sil)[0]:
        out[i], _ = dsp.mix(X[i], noise[nz], snr, rng, gain=g_med)
    return out


def apply(method, Yfull, params):
    return np.stack([dsp.preprocess(method, y, params) for y in Yfull])


def normalize(F, stats):
    mu, sd = stats
    return ((F - mu) / sd)[..., None]


def macro_f1(y, p):
    return f1_score(y, p, labels=range(len(C.CLASSES)), average="macro", zero_division=0)


def pair_confusion(y, p):
    """Tỉ lệ nhầm giữa hai lệnh trong cùng cặp (mở X -> tắt X và ngược lại)."""
    idx = {c: i for i, c in enumerate(C.CLASSES)}
    out = {}
    for a, b in C.PAIRS:
        ia, ib = idx[a], idx[b]
        n_ab = np.sum((y == ia) & (p == ib)); n_a = np.sum(y == ia)
        n_ba = np.sum((y == ib) & (p == ia)); n_b = np.sum(y == ib)
        out[f"{a}->{b}"] = n_ab / max(n_a, 1)
        out[f"{b}->{a}"] = n_ba / max(n_b, 1)
    return out


def cm(y, p):
    return confusion_matrix(y, p, labels=range(len(C.CLASSES)))
