"""Hình cho đề cương và báo cáo: sơ đồ khối, đáp ứng Butterworth, spectrogram, kết quả."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy import signal
import config as C
import dsp

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def block_diagram(path=C.FIG / "so_do_khoi.png"):
    fig, ax = plt.subplots(figsize=(11, 2.6)); ax.axis("off")
    boxes = [("vkyc-data\nlệnh sạch\n16 kHz, 2 s", "#dbe9f6"), ("Trộn nhiễu\nquạt / TV\n10, 0, −5 dB", "#fde2c8"),
             ("Tiền xử lý\nP0 bỏ qua\nP1 Butterworth\nP2 Phổ trừ", "#d5f0dd"), ("Log-mel\n40 dải\n25/10 ms", "#ece0f5"),
             ("DS-CNN\n(huấn luyện sạch,\ngiữ trọng số)", "#ece0f5"), ("8 lớp:\n6 lệnh mở/tắt\n+ khác\n+ im lặng", "#f6dada")]
    w, gap = 1.55, 0.32
    for i, (t, c) in enumerate(boxes):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0.15), w, 0.75, boxstyle="round,pad=0.03", fc=c, ec="#333"))
        ax.text(x + w / 2, 0.525, t, ha="center", va="center", fontsize=9)
        if i < len(boxes) - 1:
            ax.annotate("", (x + w + gap - 0.03, 0.525), (x + w + 0.03, 0.525), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.text(2 * (w + gap) + w / 2, 0.02, "đoạn nền 0,5 s trước lệnh → ước lượng phổ nhiễu cho P2", ha="center", fontsize=8, style="italic")
    ax.set_xlim(-0.1, 6 * (w + gap)); ax.set_ylim(-0.05, 1)
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


def butterworth_response(path=C.FIG / "butterworth.png"):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    for lo, hi in C.BP_CANDIDATES:
        sos = dsp.butter_bandpass(lo, hi)
        f, h = signal.sosfreqz(sos, worN=8192, fs=C.FS)
        axs[0].semilogx(f[1:], 20 * np.log10(np.abs(h[1:]) + 1e-12), label=f"{lo}–{hi} Hz")
    for order in [2, 4, 6]:
        sos = dsp.butter_bandpass(100, 4000, order)
        f, h = signal.sosfreqz(sos, worN=8192, fs=C.FS)
        axs[1].semilogx(f[1:], 20 * np.log10(np.abs(h[1:]) + 1e-12), label=f"N = {order} (bậc {2*order})")
    for a, t in zip(axs, ["Ba dải thông ứng viên (N = 4)", "Ảnh hưởng của bậc, dải 100–4000 Hz"]):
        a.axhline(-3, color="k", ls=":", lw=1); a.set_ylim(-60, 3); a.set_xlim(20, 8000)
        a.set_xlabel("Tần số (Hz)"); a.set_ylabel("|H(f)| (dB)"); a.set_title(t); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def spectrogram_panel(sigs, titles, path, suptitle=None):
    fig, axs = plt.subplots(1, len(sigs), figsize=(3.2 * len(sigs), 3), sharey=True)
    for a, s, t in zip(np.atleast_1d(axs), sigs, titles):
        f, tt, Z = signal.stft(s, fs=C.FS, nperseg=C.WIN, noverlap=C.WIN - C.HOP, nfft=C.NFFT)
        a.pcolormesh(tt, f, 20 * np.log10(np.abs(Z) + 1e-6), shading="auto", vmin=-110, vmax=-20, cmap="magma")
        a.set_title(t, fontsize=9); a.set_xlabel("Thời gian (s)"); a.grid(False)
    np.atleast_1d(axs)[0].set_ylabel("Tần số (Hz)")
    if suptitle: fig.suptitle(suptitle, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def result_figures(df, preds, y, X, noise, params):
    from tune import conditions
    from common import make_condition, cm
    # 1) macro-F1 theo SNR
    fig, axs = plt.subplots(1, len(C.NOISES), figsize=(10, 3.6), sharey=True)
    xs = ["sạch"] + [str(s) for s in C.SNRS]
    for a, nz in zip(axs, C.NOISES):
        for meth, mk in zip(["P0", "P1", "P2"], "os^"):
            m, sd = [], []
            for cond in ["sach_inf"] + [f"{nz}_{s}" for s in C.SNRS]:
                v = df[(df.dieu_kien == cond) & (df.method == meth)].macro_f1
                m.append(v.mean()); sd.append(v.std())
            a.errorbar(xs, m, yerr=sd, marker=mk, capsize=3, label=meth)
        a.set_title(f"Nhiễu {nz}"); a.set_xlabel("SNR (dB)"); a.legend()
    axs[0].set_ylabel("macro-F1 (TB ± ĐLC theo seed)")
    fig.tight_layout(); fig.savefig(C.FIG / "f1_theo_snr.png", dpi=180); plt.close(fig)
    # 2) ma trận nhầm lẫn ở 0 dB (seed đầu)
    s0 = C.TRAIN_SEEDS[0]
    for nz in C.NOISES:
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
        for a, meth in zip(axs, ["P0", "P1", "P2"]):
            M = cm(y, preds[(f"{nz}_0", meth, s0)])
            Mn = M / M.sum(1, keepdims=True).clip(1)
            a.imshow(Mn, cmap="Blues", vmin=0, vmax=1); a.grid(False)
            a.set_xticks(range(len(C.CLASSES)), C.CLASSES, rotation=60, fontsize=7)
            a.set_yticks(range(len(C.CLASSES)), C.CLASSES, fontsize=7)
            for i in range(len(C.CLASSES)):
                for j in range(len(C.CLASSES)):
                    a.text(j, i, f"{Mn[i, j]:.2f}", ha="center", va="center", fontsize=6,
                           color="w" if Mn[i, j] > 0.5 else "k")
            a.set_title(f"{meth} – {nz} 0 dB"); a.set_xlabel("Dự đoán"); a.set_ylabel("Thực tế")
        fig.tight_layout(); fig.savefig(C.FIG / f"cm_{nz}_0dB.png", dpi=180); plt.close(fig)
    # 3) spectrogram một ca đúng, một ca sai (nhiễu đầu tiên, 0 dB)
    conds = conditions(); k = conds.index((C.NOISES[0], 0))
    Yf = make_condition(X, y, noise, C.NOISES[0], 0, seed=500 + k)
    p0 = preds[(f"{C.NOISES[0]}_0", "P0", s0)]
    cmd_idx = np.where(y < len(C.COMMANDS))[0]
    for tag, pick in [("dung", cmd_idx[p0[cmd_idx] == y[cmd_idx]]), ("sai", cmd_idx[p0[cmd_idx] != y[cmd_idx]])]:
        if len(pick) == 0: continue
        i = pick[0]
        sigs = [X[i], Yf[i][C.LEAD:], dsp.preprocess("P1", Yf[i], params["P1"]), dsp.preprocess("P2", Yf[i], params["P2"])]
        tt = ["Sạch", f"{C.NOISES[0]} 0 dB (P0)", "Sau P1", "Sau P2"]
        tt = [f"{t}\n→ {C.CLASSES[preds[(c, m, s0)][i]]}" if c else t for t, c, m in
              zip(tt, [None, f"{C.NOISES[0]}_0", f"{C.NOISES[0]}_0", f"{C.NOISES[0]}_0"], [None, "P0", "P1", "P2"])]
        spectrogram_panel(sigs, tt, C.FIG / f"spec_ca_{tag}.png", f"Mẫu thật: {C.CLASSES[y[i]]}")


if __name__ == "__main__":
    C.FIG.mkdir(exist_ok=True)
    block_diagram(); butterworth_response()
