"""RQ5 dùng hai nhánh huấn luyện song song về thiết kế, đánh giá trên cùng mảng đầu vào."""
import numpy as np
import pandas as pd
import config as C
from evaluate import mcnemar, false_trigger, bootstrap_f1, interval
from common import macro_f1

THU_TU = ["sach_inf", "quat_10", "quat_0", "quat_-5", "tv_10", "tv_0", "tv_-5"]
SIL = C.CLASSES.index(C.SILENCE)


def lenh_bi_bo_qua(y, p):
    """Tỉ lệ mẫu LỆNH (6 lệnh mở/tắt) bị mô hình nhận thành im lặng."""
    cmd = np.isin(y, [C.CLASSES.index(c) for c in C.COMMANDS])
    return float(np.mean(p[cmd] == SIL))


def main():
    with np.load(C.WORK / "predictions.npz") as archive:
        if "speakers" not in archive or "control|sach_inf|P0|" + str(C.TRAIN_SEEDS[0]) not in archive:
            raise SystemExit("Thiếu dự đoán ghép cặp, chạy lại train, tune và evaluate của v7.")
        y, spk = archive["y"], archive["speakers"]
        a = {k.removeprefix("control|"): archive[k] for k in archive.files if k.startswith("control|")}
        b = {k: archive[k] for k in archive.files if "|" in k and not k.startswith("control|")}
    seeds = C.TRAIN_SEEDS
    expected = {f"{cond}|{m}|{s}" for cond in THU_TU for m in ("P0", "P1", "P2") for s in seeds}
    if set(a) != expected or set(b) != expected or spk.shape != y.shape or any(
            p.shape != y.shape for d in (a, b) for p in d.values()):
        raise ValueError("Thiếu hoặc lệch dự đoán giữa hai nhóm.")
    rows, mc = [], []
    for cond in THU_TU:
        for meth in ["P0", "P1", "P2"]:
            for lan, d in [("lan_1", a), ("lan_2", b)]:
                for s in seeds:
                    p = d[f"{cond}|{meth}|{s}"]
                    rows.append({"dieu_kien": cond, "method": meth, "lan": lan, "seed": s,
                                 "macro_f1": macro_f1(y, p), "phat_nham": false_trigger(y, p),
                                 "lenh_bi_bo_qua": lenh_bi_bo_qua(y, p)})
            draws = bootstrap_f1(y, [d[f"{cond}|{meth}|{s}"] for d in (a, b) for s in seeds], spk)
            control, mixed = np.split(draws, 2)
            lo, hi = interval((mixed - control).mean(axis=0))
            s0 = seeds[0]
            n1, n2, pv = mcnemar(y, a[f"{cond}|{meth}|{s0}"], b[f"{cond}|{meth}|{s0}"])
            mc.append({"dieu_kien": cond, "method": meth, "lan1_dung_rieng": n1, "lan2_dung_rieng": n2, "p_value": pv, "delta_low": lo, "delta_high": hi})
    df = pd.DataFrame(rows)
    df.to_csv(C.WORK / "rq5_chi_tiet.csv", index=False)
    t = df.groupby(["dieu_kien", "method", "lan"])[["macro_f1", "phat_nham", "lenh_bi_bo_qua"]].mean().unstack("lan")
    t.columns = [f"{m}_{l}" for m, l in t.columns]
    t = t.reindex(pd.MultiIndex.from_product([THU_TU, ["P0", "P1", "P2"]], names=["dieu_kien", "method"]))
    t["f1_tang"] = t.macro_f1_lan_2 - t.macro_f1_lan_1
    t = t.join(pd.DataFrame(mc).set_index(["dieu_kien", "method"]))
    t.to_csv(C.WORK / "rq5_bang.csv")
    cols = ["macro_f1_lan_1", "macro_f1_lan_2", "f1_tang", "delta_low", "delta_high", "phat_nham_lan_1", "phat_nham_lan_2",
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
        ax.bar(x - w / 2, p0[f"{k}_lan_1"], w, label="Đối chứng: im lặng tổng hợp")
        ax.bar(x + w / 2, p0[f"{k}_lan_2"], w, label="V7: thêm nhiễu thật")
        ax.set_xticks(x); ax.set_xticklabels(p0.index, rotation=30); ax.set_title(ten); ax.set_ylim(0, 1)
    axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(C.FIG / "rq5_so_sanh.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
