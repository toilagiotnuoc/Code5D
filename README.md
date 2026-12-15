# Nhóm 5D – DSP501: Tiền xử lý tín hiệu số cho nhận dạng lệnh "mở/tắt" tiếng Việt trong nhiễu

Mã nguồn cho đề cương cập nhật (12/2026). Một mô hình DS-CNN + log-mel, huấn luyện trên dữ liệu sạch,
giữ nguyên trọng số và so sánh 3 cấu hình tiền xử lý trên cùng bản ghi kiểm thử:
**P0** đối chứng (bỏ qua) · **P1** lọc thông dải Butterworth · **P2** phổ trừ.
Nhiễu quạt và TV ở 10, 0, −5 dB và điều kiện sạch.

## 0. Hai notebook
- `Nhom5D_Notebook_GiaiThich_v1.ipynb` – **bản gửi thầy**: giải thích từng khối (trộn SNR, Butterworth, phổ trừ, log-mel, DS-CNN, McNemar) có công thức, mã và kết quả đã chạy sẵn trên tín hiệu tổng hợp; mở ra là xem được, không cần dữ liệu.
- `Nhom5D_chay_thi_nghiem.ipynb` – hướng dẫn chạy toàn bộ thí nghiệm trên vkyc-data, từng bước có ô kiểm tra.

## 1. Cài đặt
```
pip install -r requirements.txt
```
Python 3.10+. `pilot.py` và `prepare_data.py` không cần TensorFlow.

## 2. Chuẩn bị dữ liệu
1. Tải https://github.com/nmnhut/vkyc-data, giải nén các file ZIP trong `recordings/` vào
   `data/vkyc/recordings/<ten_lenh>/*.wav` (mỗi lệnh một thư mục).
   Kiểm tra tên thư mục 6 lệnh khớp `config.COMMANDS` (`mo_tivi`, `tat_tivi`, `mo_dieu_hoa`,
   `tat_dieu_hoa`, `mo_nhac`, `tat_nhac`); nếu khác thì sửa trong `config.py`.
2. Thu nhiễu bằng **cùng một điện thoại**, đặt cách 1–2 m, mỗi loại ≥ 10 phút, lưu WAV:
   `data/noise/quat.wav` (quạt đứng, số 2) và `data/noise/tv.wav` (TV phát thời sự/nhạc).
   Nửa đầu mỗi file dùng cho tập dev, nửa sau cho tập test.

## 3. Chạy bằng Jupyter (khuyên dùng)
Mở `Nhom5D_chay_thi_nghiem.ipynb` trong thư mục này và chạy lần lượt từng ô. Notebook tự giải nén các file ZIP của vkyc-data đặt trong `data/vkyc_zip/`.

## 3b. Hoặc chạy từng bước bằng dòng lệnh
| Bước | Lệnh | Kết quả |
|---|---|---|
| 1 | `python figures.py` | `figs/so_do_khoi.png`, `figs/butterworth.png` |
| 2 | `python prepare_data.py` | `work/{train,dev,test}.npz`, `work/meta.csv`, nhiễu dev/test |
| 3 | `python pilot.py` | kiểm tra SNR đo lại, spectrogram đầu ra bộ lọc, khả năng phân biệt mở/tắt |
| 4 | `python train.py` | `work/dscnn_s{1,2,3}.keras` (huấn luyện trên dữ liệu sạch) |
| 5 | `python tune.py` | `work/params.json`: dải Butterworth và (α, β) phổ trừ chọn trên tập dev |
| 6 | `python evaluate.py` | `work/bang_tong_hop.csv`, `mcnemar.csv`, `thoi_gian.csv`, hình trong `figs/` |

Hoặc `python run_all.py`.

## 4. Tệp mã
| Tệp | Nội dung |
|---|---|
| `config.py` | mọi tham số (fs, độ dài, lớp, SNR, bậc lọc, STFT, huấn luyện) |
| `audio_io.py` | đọc WAV, đổi mono 16 kHz, cắt/đệm 2 s quanh tâm năng lượng |
| `dsp.py` | công suất tiếng nói, trộn nhiễu theo SNR, Butterworth, phổ trừ |
| `features.py` | log-mel 40 dải bằng NumPy |
| `model.py` | DS-CNN (~24 nghìn tham số) |
| `common.py` | tạo điều kiện nhiễu, macro-F1, nhầm lẫn trong cặp mở/tắt |
| `tests/smoke_test.py` + `tools/make_fake_data.py` | chạy thử toàn bộ code bằng dữ liệu giả, không cần TensorFlow |

## 5. Nguyên tắc để kết quả đáng tin
- Chia theo **người nói** (70/15/15); người trong tập test không có trong train/dev.
- Tham số bộ lọc chỉ chọn trên **dev**; tập **test** chỉ dùng một lần ở bước 6.
- Cùng một seed trộn nhiễu cho mọi phương pháp → so sánh ghép cặp (McNemar).
- `tools/make_fake_data.py` chỉ để kiểm tra code; **không** báo cáo số liệu từ dữ liệu giả.
