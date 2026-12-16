# Kiểm tra notebook Nhóm 5D v6 · 16/12/2026

**Bản hiệu chỉnh đã chuyển thành [v7](Nhom5D_chay_thi_nghiem_v7.ipynb)** — Đã chạy thành công đến RQ5 trên tín hiệu tổng hợp. Chưa có bộ lệnh thật và bốn bản ghi nhiễu để đo lại kết quả thực nghiệm. Hướng dẫn hiện hành nằm trong [README](README.md).

## Kiểm chứng sau sửa

- Cả 5 kiểm thử trong test_v7.py đạt. Với phép thử 400 Hz, −5 dB ở dưới, RMS trả về sau sửa là 0,212760, khớp phép tách độc lập bằng bình phương tối thiểu.
- Huấn luyện 2 nhóm × 3 seed, một epoch mỗi mô hình. Đối chứng và nhóm chính chỉ khác 12/24 mẫu im lặng train trên bộ dữ liệu thử. Hai nhóm dùng chung mảng sau lọc cho từng điều kiện và không còn phụ thuộc work_v1.
- Đầu ra có 161 dòng dò tham số, 63 dòng đánh giá chính, 14 kiểm định McNemar và 126 dòng chi tiết RQ5. Đã kiểm tra 21 dòng tổng hợp và 21 dòng so sánh RQ5. Đã đối chiếu bootstrap với phép lấy mẫu trực tiếp.
- Đã chạy các bước tính toán bằng Python với WAV sẵn có, chưa chạy giao diện Jupyter hoặc chuyển đổi M4A. Số liệu báo cáo cũ thuộc [notebook lưu trữ](archive/Nhom5D_chay_thi_nghiem_v6.ipynb). Các nhận xét phía dưới ghi lại trạng thái trước sửa.

## Đối chiếu đề cương

Nguồn là mục 1.6, Bảng 1 của [báo cáo v1](file:///C:/Users/Cosmo/Downloads/Bao_cao_Nhom5D_lenh_mo_tat_vkyc_v1.docx). Chưa tìm thấy bản đề cương độc lập. Phần dưới chỉ xác nhận các thay đổi được báo cáo ghi lại.

| Nội dung | Đề cương 12/2026 | V6 |
|---|---|---|
| Im lặng khi train | Nền nhân tạo | 351/702 mẫu từ hai bản ghi riêng theo đầu ra đã lưu |
| Câu hỏi | RQ1–RQ4 | Giữ đủ và thêm RQ5 |
| Lưới phổ trừ | 3 α × 3 β | 5 α × 4 β, thêm α = 6, 8 và β = 0,1 |
| Dừng sớm | patience 5 từ đầu | patience 8, bỏ qua 10 epoch đầu theo train.py |
| Người nói | 218, chia 152/33/33 | 211, chia 147/32/32 theo đầu ra đã lưu |

Đối chiếu đầu ra đã lưu của ô đánh giá với bảng macro-F1 trong báo cáo cho thấy **21/21 giá trị trung bình khớp** ở độ chính xác 3 chữ số thập phân. P1 chọn 100–7000 Hz, P2 chọn α = 4 và β = 0,01. Với quạt 0 dB, P0 đạt 0,0399 và P2 đạt 0,5518. Với TV 10 dB, P1 đạt 0,4832, cao hơn P2 ở 0,4639. Nên nêu ngoại lệ này trong nhận xét RQ2.

## Kiểm tra mới trên máy

Python 3.14.6, TensorFlow 2.22.0rc0. Kiểm tra cú pháp 14 file Python và 19 ô code, bỏ qua lệnh magic %pip. Chạy các bước tính toán bằng Python trên bản sao, dùng WAV PCM, đọc tệp ảnh thay cho hiển thị IPython. Không kiểm thử cài đặt Jupyter, chuyển M4A hay giải nén dữ liệu thật.

- Tạo 140 WAV tín hiệu tổng hợp từ 20 mã người nói giả lập và 40 mẫu im lặng. Bốn tệp nhiễu giả lập dài 20 giây mỗi tệp. Seed tạo dữ liệu 123, seed chia tập 2026. Chạy một epoch cho mỗi seed 1, 2, 3. Các điểm số từ lần thử này không dùng để đánh giá chất lượng nhận dạng.
- Chạy xong pilot, train, tune, evaluate và RQ1–RQ5. Kiểm tra được 161 dòng dò tham số, 63 dòng đánh giá, 21 dòng tổng hợp, 14 kiểm định McNemar và 126 dòng chi tiết RQ5. Đối chứng thử được huấn luyện riêng với 100% im lặng nhân tạo và lưới P2 cũ. Đã kiểm tra mảng tín hiệu và nhãn test của hai lượt giống nhau. Sau một epoch, mô hình chưa nhận đúng lệnh nào ở ca quạt 0 dB dùng để minh họa nên thiếu ảnh spec_ca_dung.png.
- Kiểm tra độc lập sáu phép trộn ở 10, 0, −5 dB. Cả ba bộ lọc Butterworth ổn định, đáp ứng tại hai biên khoảng −3,01 dB. Cả 20 cấu hình phổ trừ trả về 32.000 mẫu hữu hạn, log-mel có kích thước 198 × 40.

## Các vấn đề ghi nhận trước khi sửa

1. Bổ sung dữ liệu vkyc, bốn tệp quat.wav, tv.wav, quat_train.wav, tv_train.wav và dự đoán gốc work_v1/predictions.npz. README hiện chỉ hướng dẫn hai tệp nhiễu và trỏ tới notebook không có hậu tố v6. Ô di chuyển work sang work_v1 có thể nhận nhầm lần chạy lại v6 là lần 1. Cần xác minh nguồn trước khi di chuyển.
2. **Mức nhiễu cho lớp im lặng.** Ở dsp.py dòng 41–42, khi chống quá đỉnh, cả hỗn hợp được thu nhỏ nhưng RMS nhiễu trả về vẫn là giá trị trước thu nhỏ. Trong một phép thử với sin 400 Hz biên độ 0,8 ở −5 dB, hàm trả 1,006 trong khi RMS nhiễu thực còn 0,213. SNR của lệnh vẫn đúng. Nên nhân RMS trả về với cùng hệ số thu nhỏ, sau đó đo lại ảnh hưởng đến trung vị trong common.make_condition và tỉ lệ phát nhầm. Chưa xác định mức ảnh hưởng trên dữ liệu thật.
3. **RQ5.** rq5.py chỉ so sánh dãy nhãn. Cần đối chiếu cả ID, thứ tự mẫu và đoạn nhiễu. Xác minh hai lần dùng cùng quy tắc dừng sớm trước khi quy chênh lệch P0 riêng cho lớp im lặng. Nếu khác, chạy lại đối chứng với cùng quy tắc.
4. **Ý nghĩa thống kê.** McNemar trong evaluate.py kiểm tra đúng/sai theo cặp của seed 1. Không dùng p-value đó để kết luận macro-F1 trung bình ba seed thay đổi có ý nghĩa. Có thể báo cáo riêng McNemar và dùng bootstrap ghép cặp theo người nói cho chênh lệch macro-F1.
