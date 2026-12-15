"""Bước 2 (chạy thử trên một phần dữ liệu, theo gợi ý của thầy) - KHÔNG cần TensorFlow.
(1) Kiểm tra cách trộn SNR: SNR đo lại phải bằng SNR mục tiêu.
(2) Kiểm tra đầu ra bộ lọc: spectrogram sạch / có nhiễu / P1 / P2, năng lượng còn lại.
(3) Kiểm tra khả năng phân biệt mở/tắt: hồi quy logistic trên trung bình + độ lệch chuẩn log-mel.
Chạy:  python pilot.py"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import config as C
import dsp, figures
from common import load_split, load_noise, make_condition, apply
from features import batch_logmel

N_PILOT = 300


def summary_feat(X):
    F = batch_logmel(X)
    return np.concatenate([F.mean(1), F.std(1)], axis=1)


def main():
    C.FIG.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    X, y, _ = load_split("dev")
    noise = load_noise("dev")
    cmd = np.where(y < len(C.COMMANDS))[0]
    pick = rng.choice(cmd, min(N_PILOT, len(cmd)), replace=False)
    # (1) SNR
    rows = []
    for nz in C.NOISES:
        for snr in C.SNRS:
            Yf = make_condition(X[pick], y[pick], noise, nz, snr, seed=7)
            got = [dsp.measured_snr(X[i], yf) for i, yf in zip(pick, Yf)]
            clip = np.mean([np.max(np.abs(yf)) >= C.PEAK_MAX - 1e-9 for yf in Yf])
            rows.append({"nhieu": nz, "snr_muc_tieu": snr, "snr_do_tb": np.mean(got),
                         "snr_do_dlc": np.std(got), "ty_le_phai_thu_nho": clip})
    print("(1) Kiem tra tron SNR\n", pd.DataFrame(rows).round(3).to_string(index=False))
    # (2) đầu ra bộ lọc
    params = {"band": C.BP_CANDIDATES[0], "alpha": 2.0, "beta": 0.02}
    i = pick[0]
    for nz in C.NOISES:
        yf = make_condition(X[[i]], y[[i]], noise, nz, 0, seed=8)[0]
        p1 = dsp.preprocess("P1", yf, params); p2 = dsp.preprocess("P2", yf, params)
        figures.spectrogram_panel([X[i], yf[C.LEAD:], p1, p2], ["Sạch", f"{nz} 0 dB", "P1 Butterworth", "P2 Phổ trừ"],
                                  C.FIG / f"pilot_spec_{nz}.png", f"Pilot – {C.CLASSES[y[i]]}")
        e = lambda z: 10 * np.log10(np.mean(z ** 2) + 1e-20)
        print(f"(2) {nz}: nang luong co nhieu {e(yf[C.LEAD:]):.1f} dB, P1 {e(p1):.1f} dB, P2 {e(p2):.1f} dB")
    # (3) phân biệt cặp mở/tắt
    Xtr, ytr, _ = load_split("train")
    for a, b in C.PAIRS:
        ia, ib = C.CLASSES.index(a), C.CLASSES.index(b)
        mtr = np.isin(ytr, [ia, ib]); mdv = np.isin(y, [ia, ib])
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        itr = np.where(mtr)[0]
        itr = rng.permutation(itr)[:600]          # lấy ngẫu nhiên, vì dữ liệu train được xếp theo lớp
        clf.fit(summary_feat(Xtr[itr]), ytr[itr])
        res = {"sach": clf.score(summary_feat(X[mdv]), y[mdv])}
        for nz in C.NOISES:
            Yf = make_condition(X[mdv], y[mdv], noise, nz, 0, seed=9)
            res[f"{nz} 0dB"] = clf.score(summary_feat(np.stack([q[C.LEAD:] for q in Yf])), y[mdv])
        print(f"(3) {a} vs {b}:", {k: round(v, 3) for k, v in res.items()})


if __name__ == "__main__":
    main()
