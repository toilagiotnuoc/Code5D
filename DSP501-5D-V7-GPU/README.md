# DSP501 · Nhóm 5D · V7

Mở V7.html để xem báo cáo ngoại tuyến. Bấm từng seed để xem mọi epoch. Các ảnh PNG trong images được vẽ từ số liệu thực. Thư mục events chứa sự kiện gốc để xem bằng TensorBoard. Chạy tensorboard --logdir events --host 127.0.0.1 --port 6006 trong thư mục đã giải nén nếu chưa có máy chủ. 

## Cách kiểm tra

- training.csv tổng hợp mốc chọn của 6 mô hình. epochs.csv ghi toàn bộ epoch, thời gian và bộ nhớ GPU. tensorboard_checks.csv ghi số điểm đã khớp với mỗi chuỗi.
- capture chứa checkpoint từng epoch, JSON và CSV. mixed là nhóm chính, control là đối chứng. Mô hình đã chọn ở work_v7 và work_v7/control đi kèm norm.npz riêng. Dùng đúng bộ chuẩn hóa cho từng nhóm.
- verified_models.csv ghi kết quả nạp lại trọng số và dự đoán trên dev. predictions.npz lưu nhãn, người nói và 126 mảng dự đoán. Tệp thoi_gian.csv đo bằng TensorFlow CPU. Biểu đồ trong images và bảng trong work_v7 bao gồm RQ1–RQ5.
- logs/preparation.log chỉ chứa khâu chuẩn bị dữ liệu và pilot của lần trước. Huấn luyện đã chạy mới từ đầu. Nhật ký huấn luyện và chấm điểm của lần GPU lần lượt là gpu_train.log và score.log. Tệp .err giữ cả thông báo thư viện, kể cả cảnh báo.
- Nguồn công khai và giới hạn xem SOURCES.md. Tệp âm thanh, đặc trưng tạm và môi trường Python không nằm trong gói này.

## Môi trường

Mã nguồn Code5D được lưu kèm để đối chiếu. Các script đã chạy nằm ở scripts. Dữ liệu đã chuẩn bị bằng các module V7 trong full/work_v7 ở máy gốc. cache_dev.py tính trước log-mel. gpu_model.py dùng cùng kiến trúc với model.py qua Keras trên PyTorch CUDA. gpu_train.py huấn luyện và score.py nạp lại mô hình, chọn bộ lọc trên dev, đánh giá test và gọi phép đo CPU riêng. Đường dẫn runtime là đường dẫn của máy chạy. Đây là gói kết quả, không kèm bộ cài hoặc toàn bộ dữ liệu đầu vào.
