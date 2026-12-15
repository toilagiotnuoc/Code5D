"""RQ5: Lớp "im lặng" lấy từ nhiễu thật khi huấn luyện có giảm phát nhầm lệnh và tăng macro-F1 không,
và có làm mô hình bỏ sót lệnh thật (nhận lệnh thành im lặng) không?

So sánh LẦN CHẠY 1 (lớp im lặng chỉ là nền rất nhỏ tổng hợp, kết quả lưu trong thư mục work_v1)
với LẦN CHẠY 2 (thiết kế hiện tại, thư mục work). Hai lần chạy có cùng cách chia người nói,
cùng tập test và cùng đoạn nhiễu kiểm thử, nên có thể so sánh ghép cặp từng mẫu (McNemar).
Chạy:  python rq5.py   -> work/rq5_*.csv, figs/rq5_so_sanh.png"""
import numpy as np
import pandas as pd
import config as C
from evaluate import mcnemar, false_trigger
from common import macro_f1

V1 = C.ROOT / "work_v1"
THU_TU = ["sach_inf", "quat_10", "quat_0", "quat_-5", "tv_10", "tv_0", "tv_-5"]
SIL = C.CLASSES.index(C.SILENCE)


def lenh_bi_bo_qua(y, p):
    """Tỉ lệ mẫu LỆNH (6 lệnh mở/tắt) bị mô hình nhận thành im lặng."""
    cmd = np.isin(y, [C.CLASSES.index(c) for c in C.COMMANDS])
    return float(np.mean(p[cmd] == SIL))


def main():
    if not (V1 / "predictions.npz").exists():
        raise SystemExit("Khong thay work_v1/predictions.npz (ket qua lan chay 1).")
    a, b = np.load(V1 / "predictions.npz"), np.load(C.WORK / "predictions.npz")
    y = b["y"]
    if not np.array_equal(a["y"], y):
        raise SystemExit("Tap test cua hai lan chay khac nhau -> khong so sanh ghep cap duoc.")
    seeds = sorted({int(k.split("|")[2]) for k in b.files if k != "y"})
    rows, mc = [], []
    for cond in THU_TU:
        for meth in ["P0", "P1", "P2"]:
            for lan, d in [("lan_1", a), ("lan_2", b)]:
                for s in seeds:
                    p = d[f"{cond}|{meth}|{s}"]
                    rows.append({"dieu_kien": cond, "method": meth, "lan": lan, "seed": s,
                                 "macro_f1": macro_f1(y, p), "phat_nham": false_trigger(y, p),
                                 "lenh_bi_bo_qua": lenh_bi_bo_qua(y, p)})
            s0 = seeds[0]
            n1, n2, pv = mcnemar(y, a[f"{cond}|{meth}|{s0}"], b[f"{cond}|{meth}|{s0}"])
            mc.append({"dieu_kien": cond, "method": meth, "lan1_dung_rieng": n1, "lan2_dung_rieng": n2, "p_value": pv})
    df = pd.DataFrame(rows)
    df.to_csv(C.WORK / "rq5_chi_tiet.csv", index=False)
    t = df.groupby(["dieu_kien", "method", "lan"])[["macro_f1", "phat_nham", "lenh_bi_bo_qua"]].mean().unstack("lan")
    t.columns = [f"{m}_{l}" for m, l in t.columns]
    t = t.reindex(pd.MultiIndex.from_product([THU_TU, ["P0", "P1", "P2"]], names=["dieu_kien", "method"]))
    t["f1_tang"] = t.macro_f1_lan_2 - t.macro_f1_lan_1
    t = t.join(pd.DataFrame(mc).set_index(["dieu_kien", "method"]))
    t.to_csv(C.WORK / "rq5_bang.csv")
    cols = ["macro_f1_lan_1", "macro_f1_lan_2", "f1_tang", "phat_nham_lan_1", "phat_nham_lan_2",
            "lenh_bi_bo_qua_lan_1", "lenh_bi_bo_qua_lan_2", "lan1_dung_rieng", "lan2_dung_rieng", "p_value"]
    pd.set_option("display.width", 200)
    print(f"Trung binh {len(seeds)} seed; McNemar tren seed {seeds[0]}")
    print(t[cols].round(3).to_string())
    _ve(t)
    return t


def _ve(t):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p0 = t.xs("P0", level="method")
    x = np.arange(len(p0)); w = 0.38
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.6))
    for ax, (k, ten) in zip(axs, [("macro_f1", "Macro-F1 (P0)"), ("phat_nham", "Phát nhầm lệnh khi chỉ có nhiễu (P0)"),
                                  ("lenh_bi_bo_qua", "Lệnh bị nhận thành im lặng (P0)")]):
        ax.bar(x - w / 2, p0[f"{k}_lan_1"], w, label="Lần 1: im lặng tổng hợp")
        ax.bar(x + w / 2, p0[f"{k}_lan_2"], w, label="Lần 2: thêm nhiễu thật")
        ax.set_xticks(x); ax.set_xticklabels(p0.index, rotation=30); ax.set_title(ten); ax.set_ylim(0, 1)
    axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(C.FIG / "rq5_so_sanh.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
