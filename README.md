# Nhóm 5D – DSP501: Tiền xử lý tín hiệu số cho nhận dạng lệnh "mở/tắt" tiếng Việt trong nhiễu

Mã nguồn cho đề cương cập nhật (12/2026). Một mô hình DS-CNN + log-mel, huấn luyện trên dữ liệu sạch,
giữ nguyên trọng số và so sánh 3 cấu hình tiền xử lý trên cùng bản ghi kiểm thử:
**P0** đối chứng (bỏ qua) · **P1** lọc thông dải Butterworth · **P2** phổ trừ.
Nhiễu quạt và TV ở 10, 0, −5 dB và điều kiện sạch.

## Chạy bản v7

Từ thư mục Code5D, dùng cùng môi trường Python cho terminal và kernel. Đã kiểm tra phần tính toán trên Python 3.14.6 với TensorFlow 2.22.0rc0. Khi tạo môi trường mới, nên dùng Python 3.11 hoặc 3.12 để cài bản TensorFlow ổn định.

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_v7
python -m jupyterlab
```

Mở [notebook v7](Nhom5D_chay_thi_nghiem_v7.ipynb) và chạy từ trên xuống sau khi chuẩn bị dữ liệu. [Notebook v6 gốc](Nhom5D_chay_thi_nghiem_v6.ipynb) chỉ dùng để xem số liệu lịch sử. Các module hiện tại dùng thư mục mới, không cần chuyển hay đổi tên work và work_v1. Chạy lại sẽ ghi đè các tệp cùng tên trong work_v7 và figs_v7.

### Dữ liệu cần chuẩn bị

- Dùng [vkyc-data](https://github.com/nmnhut/vkyc-data). Đặt ZIP theo tên từng lệnh trong data/vkyc_zip để notebook giải nén hoặc tự giải nén vào `data/vkyc/recordings/<tên_lệnh>/*.wav`. Cần sáu thư mục mo_tivi, tat_tivi, mo_dieu_hoa, tat_dieu_hoa, mo_nhac, tat_nhac và các thư mục lệnh khác. Tên WAV bắt đầu bằng mã người nói trước dấu gạch dưới.
- Đặt bốn bản ghi riêng trong data/noise. Dùng quat.wav và tv.wav cho dev/test, mỗi tệp chia đôi theo thời gian. Dùng quat_train.wav và tv_train.wav riêng cho train, thu ở thời điểm hoặc vị trí khác. Nên thu khoảng 10 phút mỗi tệp. Không sao chép đoạn dev/test sang train.
- Nếu nguồn là M4A, đặt hậu tố _goc.m4a thay .wav để notebook chuyển đổi bằng imageio-ffmpeg. Chạy dòng lệnh yêu cầu đã có WAV và đã giải nén dữ liệu.

### Chạy bằng dòng lệnh

Dùng `python run_all.py` hoặc chạy từng bước sau. Khi thay dữ liệu, chạy lại từ đầu.

| Lệnh | Kết quả |
|---|---|
| python figures.py | Sơ đồ và đáp ứng Butterworth trong figs_v7 |
| python prepare_data.py | Chia người nói 70/15/15, lưu các tập và silence_control.npy |
| python pilot.py | Kiểm tra trộn SNR và phổ |
| python train.py | Hai nhóm × ba seed, mô hình đối chứng trong work_v7/control |
| python tune.py | Chọn tham số trên dev với seed đầu của nhóm chính |
| python evaluate.py | Đánh giá đồng thời hai nhóm trên cùng đầu vào và tham số, lưu predictions.npz |
| python rq5.py | Bảng rq5_bang.csv, rq5_chi_tiet.csv và hình rq5_so_sanh.png |

### Đọc kết quả

Các bảng nằm trong work_v7. Trong RQ5, lan_1 là đối chứng với toàn bộ im lặng nhân tạo, lan_2 thay một nửa im lặng train bằng nhiễu thật. Hai nhóm dùng cùng lịch dừng sớm (bỏ qua 10 epoch đầu, patience 8), tập dev, thứ tự mẫu và seed. Thống kê chuẩn hóa được tính riêng từ train của từng nhóm. RQ5 không đọc các lần chạy lịch sử. P0 là so sánh chính vì P1 và P2 được chọn trên dev của nhóm lan_2.

- bang_tong_hop.csv chứa macro-F1 trung bình các seed và khoảng 95% (ci95_low, ci95_high). Hai cột delta_vs_P0_low và delta_vs_P0_high là khoảng của chênh lệch so với P0.
- rq5_bang.csv báo cáo f1_tang = lan_2 − lan_1 và khoảng delta_low đến delta_high. Đọc cùng tỉ lệ phát nhầm và bỏ sót.
- Bootstrap ghép cặp dùng 1.000 lượt lấy mẫu lại theo người nói, mỗi mẫu im lặng là một nhóm riêng. Mỗi lượt tính macro-F1 từng seed rồi lấy trung bình trên các seed cố định. Khoảng này không bao gồm biến động do chọn seed mới. Các khoảng dùng riêng từng so sánh, chưa hiệu chỉnh đa kiểm định.
- p_value trong mcnemar.csv và rq5_bang.csv chỉ áp dụng cho đúng/sai ghép cặp của seed đầu. Không suy ra ý nghĩa thống kê của chênh lệch macro-F1 từ p_value.
