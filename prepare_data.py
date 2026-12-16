"""Bước 1: đọc vkyc-data, chọn lớp, chuẩn hóa 16 kHz / 2 s, chia theo người nói, tách file nhiễu.
Chạy:  python prepare_data.py
Kết quả: work_v7/{train,dev,test}.npz, work_v7/meta.csv, work_v7/noise_{dev,test}.npz"""
import numpy as np
import pandas as pd
import config as C
from audio_io import read_wav, fit_length, to_int16
from dsp import frame_power, speech_power

MIN_SNR_DB = 15.0   # loại bản ghi có nền ồn: SNR ước lượng < 15 dB thì không coi là "sạch"


def est_snr(x):
    """SNR nền ước lượng = công suất tiếng nói / công suất 10% khung yếu nhất."""
    p = np.sort(frame_power(x))
    floor = p[: max(1, len(p) // 10)].mean() + 1e-12
    return 10 * np.log10(speech_power(x) / floor)



def list_recordings():
    rows = []
    folders = sorted(p for p in C.RAW_DIR.iterdir() if p.is_dir() and p.name not in C.EXCLUDE)
    print("Thu muc lenh dung:", [p.name for p in folders], "| bo qua:", C.EXCLUDE)
    missing = [c for c in C.COMMANDS if c not in [p.name for p in folders]]
    if missing:
        raise SystemExit(f"Khong thay thu muc {missing}. Sua ten trong config.COMMANDS cho khop.")
    for p in folders:
        for w in sorted(p.rglob("*.wav")):
            rows.append({"path": str(w), "cmd": p.name, "speaker": w.stem.split("_")[0]})
    return pd.DataFrame(rows)


def split_speakers(df, rng):
    spk = np.array(sorted(df.speaker.unique()))
    rng.shuffle(spk)
    n = len(spk)
    a, b = int(C.SPLIT[0] * n), int((C.SPLIT[0] + C.SPLIT[1]) * n)
    part = {s: "train" for s in spk[:a]} | {s: "dev" for s in spk[a:b]} | {s: "test" for s in spk[b:]}
    return df.speaker.map(part)


def make_silence(n, rng):
    """Lớp im lặng dạng nền rất nhỏ (ồn trắng/hồng -70..-45 dBFS)."""
    out = []
    for _ in range(n):
        w = rng.standard_normal(C.CLIP)
        if rng.random() < 0.5:                       # nhiễu hồng ~ 1/f
            W = np.fft.rfft(w)
            f = np.arange(len(W)); f[0] = 1
            w = np.fft.irfft(W / np.sqrt(f), C.CLIP)
        w /= np.sqrt(np.mean(w ** 2))
        out.append(w * 10 ** (rng.uniform(-70, -45) / 20))
    return out


def real_noise_silence(n, rng, ps_ref):
    """n đoạn 2 s cắt ngẫu nhiên từ quat_train.wav / tv_train.wav (mỗi loại một nửa).
    Mức nhiễu chọn sao cho 10 log10(ps_ref / P_nhieu) đều trong SIL_SNR_RANGE, ps_ref là công suất
    tiếng nói điển hình (trung vị) của tập train -> bao trùm các mức 10 / 0 / -5 dB khi kiểm thử."""
    src = {}
    for nz, f in C.NOISE_TRAIN.items():
        p = C.NOISE_DIR / f
        if not p.exists():
            raise SystemExit(f"Chua co {p} (nhieu rieng cho huan luyen).")
        x = read_wav(p); src[nz] = x - x.mean()
    out, src_name = [], []
    for i in range(n):
        nz = C.NOISES[i % len(C.NOISES)]
        st = rng.integers(0, len(src[nz]) - C.CLIP)
        seg = src[nz][st:st + C.CLIP]
        snr = rng.uniform(*C.SIL_SNR_RANGE)
        seg = seg * np.sqrt(ps_ref / (np.mean(seg ** 2) * 10 ** (snr / 10)))
        pk = np.max(np.abs(seg))
        if pk > C.PEAK_MAX:
            seg = seg * C.PEAK_MAX / pk
        out.append(seg); src_name.append(nz + "_train")
    return out, src_name


def main():
    missing = [C.NOISE_DIR / f for f in [*(n + ".wav" for n in C.NOISES), *C.NOISE_TRAIN.values()]
               if not (C.NOISE_DIR / f).is_file()]
    if not C.RAW_DIR.exists() or missing:
        raise SystemExit(f"Kiểm tra thư mục {C.RAW_DIR} và các file nhiễu còn thiếu: {missing}")
    rng = np.random.default_rng(C.SEED)
    C.WORK.mkdir(exist_ok=True)
    (C.WORK / "paired_train.json").unlink(missing_ok=True)
    df = list_recordings()
    df["label"] = np.where(df.cmd.isin(C.COMMANDS), df.cmd, C.OTHER)
    df["split"] = split_speakers(df, rng)
    # lớp "khác": lấy ngẫu nhiên N_OTHER mẫu từ các lệnh còn lại, giữ tỉ lệ theo split
    keep = df.label != C.OTHER
    other = df[~keep]
    take = other.sample(n=min(C.N_OTHER, len(other)), random_state=C.SEED)
    df = pd.concat([df[keep], take]).reset_index(drop=True)

    X, too_long, bad, snr_est, skipped = [], 0, [], [], []
    for i, r in df.iterrows():
        try:
            raw = read_wav(r.path)
            q = est_snr(raw); snr_est.append(q)
            if q < MIN_SNR_DB or np.max(np.abs(raw)) < 1e-3:
                raise ValueError(f"nen on (SNR uoc luong {q:.1f} dB) hoac qua nho")
            x, cut = fit_length(raw)
            too_long += cut
            X.append(to_int16(x))
        except Exception as e:                       # file hỏng / nền ồn / quá nhỏ
            if len(snr_est) <= len(X): snr_est.append(np.nan)
            bad.append(i); X.append(None); skipped.append({"path": r.path, "lenh": r.cmd, "ly_do": str(e)})
    df["snr_nen_uoc_luong"] = snr_est
    df = df.drop(index=bad).reset_index(drop=True)
    X = [x for x in X if x is not None]
    if skipped:
        sk = pd.DataFrame(skipped); sk.to_csv(C.WORK / "bo_qua.csv", index=False)
        print(f"Loai {len(sk)} ban ghi nen on/hong (chi tiet: work_v7/bo_qua.csv):", sk.lenh.value_counts().to_dict())
    print(f"{len(df)} mau lenh/khac; {too_long} mau dai hon {C.CLIP_S} s da duoc cat quanh tam nang luong")
    print("So nguoi noi train/dev/test:", df.groupby("split").speaker.nunique().to_dict())

    sil = make_silence(C.N_SILENCE, rng)
    sp = rng.choice(["train", "dev", "test"], size=C.N_SILENCE, p=C.SPLIT)
    src = np.array(["tong_hop"] * C.N_SILENCE, dtype=object)
    # thay một phần mẫu im lặng của TẬP TRAIN bằng nhiễu thật (dev/test giữ nguyên)
    rng2 = np.random.default_rng(C.SEED + 9)
    tr_cmd = [i for i in range(len(X)) if df.split.iloc[i] == "train"]
    pick = rng2.choice(tr_cmd, min(500, len(tr_cmd)), replace=False)
    ps_ref = float(np.median([speech_power(X[i] / 32767) for i in pick]))
    tr_sil = np.where(sp == "train")[0]
    # Cùng thứ tự với các hàng im lặng trong train.npz. Chỉ thay phần này cho đối chứng.
    np.save(C.WORK / "silence_control.npy", np.stack([to_int16(sil[i]) for i in tr_sil]))
    thay = rng2.choice(tr_sil, int(C.SIL_REAL_FRAC * len(tr_sil)), replace=False)
    real, names = real_noise_silence(len(thay), rng2, ps_ref)
    for j, i in enumerate(thay):
        sil[i] = real[j]; src[i] = names[j]
    print(f"Lop im lang tap train: {len(tr_sil)} mau, trong do {len(thay)} mau tu nhieu that "
          f"(SNR tuong duong {C.SIL_SNR_RANGE} dB); dev/test: nen rat nho")
    df_sil = pd.DataFrame({"path": "", "cmd": C.SILENCE, "speaker": "sil", "label": C.SILENCE, "split": sp, "nguon_im_lang": src})
    X += [to_int16(s) for s in sil]
    df = pd.concat([df, df_sil]).reset_index(drop=True)
    df["y"] = df.label.map({c: i for i, c in enumerate(C.CLASSES)})
    df.to_csv(C.WORK / "meta.csv", index=False)
    X = np.stack(X)
    for s in ["train", "dev", "test"]:
        m = (df.split == s).values
        np.savez_compressed(C.WORK / f"{s}.npz", x=X[m], y=df.y.values[m], speaker=df.speaker.values[m])
    print(pd.crosstab(df.label, df.split))

    # nhiễu: mỗi file chia đôi theo thời gian -> nửa đầu cho dev (chọn tham số), nửa sau cho test
    noise = {"dev": {}, "test": {}}
    for nz in C.NOISES:
        x = read_wav(C.NOISE_DIR / f"{nz}.wav")
        x = x - x.mean()
        h = len(x) // 2
        noise["dev"][nz], noise["test"][nz] = x[:h], x[h:]
        print(f"Nhieu {nz}: {len(x)/C.FS:.0f} s")
    for s in ["dev", "test"]:
        np.savez(C.WORK / f"noise_{s}.npz", **noise[s])


if __name__ == "__main__":
    main()
