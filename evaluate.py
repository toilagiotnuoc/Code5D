"""Bước 5: đánh giá trên tập TEST: 3 cấu hình (P0, P1, P2) x 7 điều kiện x các seed.
Báo cáo: macro-F1 (trung bình ± độ lệch chuẩn theo seed, CI 95% bootstrap theo người nói),
ma trận nhầm lẫn, nhầm lẫn trong cặp mở/tắt, tỉ lệ phát nhầm lệnh khi chỉ có nhiễu,
McNemar so với P0, thời gian tiền xử lý + suy luận trên CPU.
Chạy:  python evaluate.py"""
import json, time
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import config as C
import dsp
from common import (load_split, load_noise, make_condition, apply, normalize,
                    macro_f1, pair_confusion, cm)
from features import batch_logmel, logmel
from tune import conditions

METHODS = ["P0", "P1", "P2"]


def load_models():
    import tensorflow as tf
    d = np.load(C.WORK / "norm.npz")
    stats = (d["mu"], d["sd"])
    out = {}
    for s in C.TRAIN_SEEDS:
        m = tf.keras.models.load_model(C.WORK / f"dscnn_s{s}.keras")
        out[s] = (lambda X, m=m: np.argmax(m.predict(normalize(batch_logmel(X), stats), verbose=0), axis=1))
    return out


def bootstrap_ci(y, p, groups, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    g = np.array([f"{a}_{i}" if a == "sil" else a for i, a in enumerate(groups)])   # mỗi mẫu im lặng là 1 nhóm
    ug = np.unique(g)
    idx = {u: np.where(g == u)[0] for u in ug}
    vals = []
    for _ in range(n):
        pick = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        vals.append(macro_f1(y[pick], p[pick]))
    return np.percentile(vals, [2.5, 97.5])


def mcnemar(y, pa, pb):
    """So sánh ghép cặp: b = A đúng B sai, c = A sai B đúng; kiểm định nhị thức chính xác."""
    a_ok, b_ok = pa == y, pb == y
    b, c = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
    p = binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
    return b, c, p


def false_trigger(y, p):
    sil = C.CLASSES.index(C.SILENCE)
    cmd = [C.CLASSES.index(c) for c in C.COMMANDS]
    m = y == sil
    return float(np.isin(p[m], cmd).mean()) if m.any() else np.nan


def timing(predict_one, X, params, n=100):
    """Thời gian trung bình cho 1 lệnh 2 s (batch = 1) trên CPU: tiền xử lý + log-mel + suy luận."""
    rng = np.random.default_rng(0)
    noise = load_noise("test")[C.NOISES[0]]
    rows = []
    for meth in METHODS:
        t_pre, t_all = [], []
        for x in X[:n]:
            yf, _ = dsp.mix(x, noise, 0, rng)
            t0 = time.perf_counter()
            z = dsp.preprocess(meth, yf, params[meth])
            t1 = time.perf_counter()
            predict_one(z[None])
            t2 = time.perf_counter()
            t_pre.append(t1 - t0); t_all.append(t2 - t0)
        rows.append({"method": meth, "tien_xu_ly_ms": 1e3 * np.mean(t_pre),
                     "tong_ms": 1e3 * np.mean(t_all), "RTF": np.mean(t_all) / C.CLIP_S})
    return pd.DataFrame(rows)


def main(models=None):
    models = models or load_models()
    params = json.load(open(C.WORK / "params.json"))
    X, y, spk = load_split("test")
    noise = load_noise("test")
    rows, preds = [], {}
    for k, (nz, snr) in enumerate(conditions()):
        Yf = make_condition(X, y, noise, nz, snr, seed=500 + k)     # cùng đoạn nhiễu cho mọi phương pháp
        cond = f"{nz or 'sach'}_{snr if snr is not None else 'inf'}"
        for meth in METHODS:
            Z = apply(meth, Yf, params[meth])
            for s, pred in models.items():
                p = pred(Z)
                preds[(cond, meth, s)] = p
                r = {"dieu_kien": cond, "nhieu": nz or "sach", "snr": snr, "method": meth, "seed": s,
                     "macro_f1": macro_f1(y, p), "accuracy": float(np.mean(p == y)),
                     "phat_nham_khi_im_lang": false_trigger(y, p)}
                r.update(pair_confusion(y, p))
                rows.append(r)
            print(cond, meth, np.mean([r["macro_f1"] for r in rows[-len(models):]]).round(4))
    df = pd.DataFrame(rows)
    df.to_csv(C.WORK / "ket_qua_chi_tiet.csv", index=False)

    s0 = C.TRAIN_SEEDS[0]
    summ = df.groupby(["dieu_kien", "method"]).agg(f1_tb=("macro_f1", "mean"), f1_sd=("macro_f1", "std"),
                                                  phat_nham=("phat_nham_khi_im_lang", "mean")).reset_index()
    ci, mc = [], []
    for _, r in summ.iterrows():
        p = preds[(r.dieu_kien, r.method, s0)]
        ci.append(bootstrap_ci(y, p, spk))
        if r.method != "P0":
            b, c, pv = mcnemar(y, preds[(r.dieu_kien, "P0", s0)], p)
            mc.append({"dieu_kien": r.dieu_kien, "so_sanh": f"{r.method} vs P0", "P0_dung_rieng": b,
                       f"{r.method}_dung_rieng": c, "p_value": pv})
    summ["ci95_low_seed1"], summ["ci95_high_seed1"] = [c[0] for c in ci], [c[1] for c in ci]
    summ.to_csv(C.WORK / "bang_tong_hop.csv", index=False)
    pd.DataFrame(mc).to_csv(C.WORK / "mcnemar.csv", index=False)
    np.savez(C.WORK / "predictions.npz", y=y, **{f"{a}|{b}|{c}": v for (a, b, c), v in preds.items()})

    one = models[s0]
    t = timing(lambda z: one(z), X, params)
    t.to_csv(C.WORK / "thoi_gian.csv", index=False)
    print(summ.round(4).to_string(index=False)); print(t.round(3).to_string(index=False))

    import figures
    figures.result_figures(df, preds, y, X, noise, params)


if __name__ == "__main__":
    main()
