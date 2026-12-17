"""Bước 3: huấn luyện DS-CNN trên dữ liệu SẠCH (không trộn nhiễu), lặp với nhiều seed.
Chạy:  python train.py"""
import json
import numpy as np
import config as C
from common import load_split, normalize
from features import batch_logmel
from model import build_dscnn


def main():
    manifest = C.WORK / "paired_train.json"
    manifest.unlink(missing_ok=True)
    for control in (False, True):
        print("RQ5: im lặng tổng hợp" if control else "V7: im lặng hỗn hợp")
        _train(control)
    manifest.write_text(json.dumps(dict(seeds=C.TRAIN_SEEDS, patience=C.PATIENCE,
        warmup=C.WARMUP_EPOCHS, epochs=C.EPOCHS, batch=C.BATCH, lr=C.LR,
        real_fraction=C.SIL_REAL_FRAC), indent=2), encoding="utf8")


def _train(control):
    import tensorflow as tf
    folder = C.WORK / "control" if control else C.WORK
    folder.mkdir(exist_ok=True)
    Xtr, ytr, _ = load_split("train")
    if control:
        mask = ytr == C.CLASSES.index(C.SILENCE)
        silence = np.load(C.WORK / "silence_control.npy")
        if silence.shape != (mask.sum(), C.CLIP):
            raise ValueError("Dữ liệu đối chứng không khớp, chạy lại prepare_data.py.")
        Xtr[mask] = silence.astype(np.float64) / 32767
    Xdv, ydv, _ = load_split("dev")
    Ftr, Fdv = batch_logmel(Xtr), batch_logmel(Xdv)
    mu, sd = Ftr.mean(axis=(0, 1)), Ftr.std(axis=(0, 1)) + 1e-6   # chuẩn hóa theo từng dải mel, chỉ từ tập train
    np.savez(folder / "norm.npz", mu=mu, sd=sd)
    Ftr, Fdv = normalize(Ftr, (mu, sd)), normalize(Fdv, (mu, sd))
    hist = {}
    for s in C.TRAIN_SEEDS:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(s)
        m = build_dscnn(Ftr.shape[1:], len(C.CLASSES))
        if s == C.TRAIN_SEEDS[0]:
            m.summary()
        # Bỏ qua 10 epoch đầu vì thống kê BatchNorm chưa ổn định nên
        # val_loss thường tăng; nếu dừng quá sớm, mô hình bị giữ ở trọng số epoch 1 và chỉ đoán một lớp.
        cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=C.PATIENCE, start_from_epoch=C.WARMUP_EPOCHS,
                                               restore_best_weights=True)]
        h = m.fit(Ftr, ytr, validation_data=(Fdv, ydv), epochs=C.EPOCHS,
                  batch_size=C.BATCH, callbacks=cb, verbose=2)
        best = max(h.history["val_accuracy"])
        print(f"seed {s}: {len(h.history['loss'])} epoch, val_accuracy tot nhat {best:.4f}")
        if best < 0.5:
            print(f"CANH BAO: seed {s} khong hoc duoc (val_accuracy < 0.5) - kiem tra lai truoc khi danh gia")
        m.save(folder / f"dscnn_s{s}.keras")
        hist[s] = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    (folder / "train_history.json").write_text(json.dumps(hist, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
