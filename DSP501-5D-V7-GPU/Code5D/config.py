"""Cấu hình chung cho toàn bộ thí nghiệm (một chỗ duy nhất để đổi tham số)."""
from pathlib import Path

# ---- Đường dẫn ----
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "vkyc" / "recordings"   # giải nén các file ZIP của vkyc-data vào đây (mỗi lệnh một thư mục)
NOISE_DIR = ROOT / "data" / "noise"               # quat.wav, tv.wav: dev/test; quat_train.wav, tv_train.wav: chỉ cho lớp im lặng khi huấn luyện
WORK = ROOT / "work_v7"                           # tách khỏi kết quả lịch sử
FIG = ROOT / "figs_v7"

# ---- Tín hiệu ----
FS = 16000             # tần số lấy mẫu (Hz)
CLIP_S = 2.0           # độ dài một mẫu lệnh (s): lệnh vkyc có 2-4 âm tiết nên dùng 2 s thay vì 1 s
CLIP = int(FS * CLIP_S)
LEAD_S = 0.5           # đoạn nền chỉ có nhiễu đặt trước lệnh, dùng để ước lượng phổ nhiễu (phổ trừ)
LEAD = int(FS * LEAD_S)

# ---- Lớp ----
COMMANDS = ["mo_tivi", "tat_tivi", "mo_dieu_hoa", "tat_dieu_hoa", "mo_nhac", "tat_nhac"]
PAIRS = [("mo_tivi", "tat_tivi"), ("mo_dieu_hoa", "tat_dieu_hoa"), ("mo_nhac", "tat_nhac")]
OTHER, SILENCE = "khac", "im_lang"
CLASSES = COMMANDS + [OTHER, SILENCE]
N_OTHER = 1000         # số mẫu lớp "khác" lấy ngẫu nhiên từ 13 lệnh còn lại của vkyc-data
EXCLUDE = ["invalid"]  # thư mục không phải lệnh hợp lệ trong vkyc-data, không dùng cho lớp "khác"
N_SILENCE = 1000       # số mẫu lớp "im lặng"
# Lớp im lặng của tập TRAIN: một nửa là nền rất nhỏ (tổng hợp), một nửa là nhiễu thật lấy từ hai bản ghi
# RIÊNG cho huấn luyện (khác vị trí/thời điểm/chương trình so với quat.wav, tv.wav dùng cho dev/test).
NOISE_TRAIN = {"quat": "quat_train.wav", "tv": "tv_train.wav"}
SIL_REAL_FRAC = 0.5          # tỉ lệ mẫu im lặng của tập train lấy từ nhiễu thật
SIL_SNR_RANGE = (-10, 30)    # mức nhiễu, quy về SNR so với tiếng nói điển hình của tập train (dB)

# ---- Chia dữ liệu theo người nói ----
SPLIT = (0.70, 0.15, 0.15)   # train / dev / test
SEED = 2026
TRAIN_SEEDS = [1, 2, 3]       # số lần huấn luyện lặp lại

# ---- Nhiễu ----
NOISES = ["quat", "tv"]
SNRS = [10, 0, -5]            # dB, cộng thêm điều kiện sạch
PEAK_MAX = 0.99               # chống cắt đỉnh

# ---- P1: lọc thông dải Butterworth ----
BP_ORDER = 4                                   # bậc nguyên mẫu thông thấp -> bộ lọc thông dải bậc 8
BP_CANDIDATES = [(100, 4000), (300, 3400), (100, 7000)]   # chọn trên tập dev

# ---- P2: phổ trừ (Berouti) ----
SS_ALPHA = [1.0, 2.0, 4.0, 6.0, 8.0]    # hệ số trừ quá mức
SS_BETA = [0.01, 0.02, 0.05, 0.1]       # sàn phổ

# ---- STFT / log-mel (dùng chung cho phổ trừ và đặc trưng) ----
WIN = 400        # 25 ms
HOP = 160        # 10 ms
NFFT = 512
N_MELS = 40
FMIN, FMAX = 20, 8000

# ---- Huấn luyện ----
EPOCHS = 40
PATIENCE = 8
WARMUP_EPOCHS = 10
BATCH = 64
LR = 1e-3
