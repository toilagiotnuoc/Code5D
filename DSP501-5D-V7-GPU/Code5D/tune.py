"""Bước 4: chọn tham số bộ lọc trên tập DEV (không bao giờ dùng tập test để chọn).
P1: dải thông trong BP_CANDIDATES; P2: (alpha, beta) trong lưới SS_ALPHA x SS_BETA.
Tiêu chí: macro-F1 trung bình trên 7 điều kiện dev (sạch + 2 nhiễu x 3 SNR).
Chạy:  python tune.py   -> work_v7/params.json, work_v7/tune.csv"""
import json, itertools
import numpy as np
import pandas as pd
import config as C
from common import load_split, load_noise, make_condition, apply, normalize, macro_f1
from features import batch_logmel


def conditions():
    return [(None, None)] + [(nz, snr) for nz in C.NOISES for snr in C.SNRS]


def predict_fn():
    import tensorflow as tf
    m = tf.keras.models.load_model(C.WORK / f"dscnn_s{C.TRAIN_SEEDS[0]}.keras")
    d = np.load(C.WORK / "norm.npz")
    return lambda X: np.argmax(m.predict(normalize(batch_logmel(X), (d["mu"], d["sd"])), verbose=0), axis=1)


def main(predict=None):
    predict = predict or predict_fn()
    X, y, _ = load_split("dev")
    noise = load_noise("dev")
    cands = [("P1", {"band": b}) for b in C.BP_CANDIDATES] + \
            [("P2", {"alpha": a, "beta": b}) for a, b in itertools.product(C.SS_ALPHA, C.SS_BETA)]
    rows = []
    for k, (nz, snr) in enumerate(conditions()):
        Yf = make_condition(X, y, noise, nz, snr, seed=100 + k)
        for meth, p in cands:
            f1 = macro_f1(y, predict(apply(meth, Yf, p)))
            rows.append({"method": meth, "params": json.dumps(p), "noise": nz or "sach", "snr": snr, "f1": f1})
            print(meth, p, nz, snr, round(f1, 4))
    df = pd.DataFrame(rows)
    df.to_csv(C.WORK / "tune.csv", index=False)
    best = df.groupby(["method", "params"]).f1.mean().reset_index()
    chosen = {m: json.loads(best[best.method == m].sort_values("f1").iloc[-1].params) for m in ["P1", "P2"]}
    chosen["P0"] = {}
    json.dump(chosen, open(C.WORK / "params.json", "w"), indent=1)
    print("Tham so chon:", chosen)
    return chosen


if __name__ == "__main__":
    main()
