"""Bước 3: huấn luyện DS-CNN trên dữ liệu SẠCH (không trộn nhiễu), lặp với nhiều seed.
Chạy:  python train.py"""
import json
import numpy as np
import config as C
from common import load_split, normalize
from features import batch_logmel
from model import build_dscnn


def main():
    import tensorflow as tf
    Xtr, ytr, _ = load_split("train")
    Xdv, ydv, _ = load_split("dev")
    Ftr, Fdv = batch_logmel(Xtr), batch_logmel(Xdv)
    mu, sd = Ftr.mean(axis=(0, 1)), Ftr.std(axis=(0, 1)) + 1e-6   # chuẩn hóa theo từng dải mel, chỉ từ tập train
    np.savez(C.WORK / "norm.npz", mu=mu, sd=sd)
    Ftr, Fdv = normalize(Ftr, (mu, sd)), normalize(Fdv, (mu, sd))
    hist = {}
    for s in C.TRAIN_SEEDS:
        tf.keras.utils.set_random_seed(s)
        m = build_dscnn(Ftr.shape[1:], len(C.CLASSES))
        if s == C.TRAIN_SEEDS[0]:
            m.summary()
        # Chỉ bắt đầu xét dừng sớm từ epoch 10: ở vài epoch đầu thống kê BatchNorm chưa ổn định nên
        # val_loss thường tăng; nếu dừng quá sớm, mô hình bị giữ ở trọng số epoch 1 và chỉ đoán một lớp.
        cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, start_from_epoch=10,
                                               restore_best_weights=True)]
        h = m.fit(Ftr, ytr, validation_data=(Fdv, ydv), epochs=C.EPOCHS,
                  batch_size=C.BATCH, callbacks=cb, verbose=2)
        best = max(h.history["val_accuracy"])
        print(f"seed {s}: {len(h.history['loss'])} epoch, val_accuracy tot nhat {best:.4f}")
        if best < 0.5:
            print(f"CANH BAO: seed {s} khong hoc duoc (val_accuracy < 0.5) - kiem tra lai truoc khi danh gia")
        m.save(C.WORK / f"dscnn_s{s}.keras")
        hist[s] = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    json.dump(hist, open(C.WORK / "train_history.json", "w"), indent=1)


if __name__ == "__main__":
    main()
