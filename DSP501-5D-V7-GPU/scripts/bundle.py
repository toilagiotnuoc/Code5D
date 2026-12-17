"""Bundle results only, without third-party audio, Python runtimes or temporary features."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json,hashlib,shutil,base64
import pandas as pd
import numpy as np
from plots import base,run,work,output,plots
from report import report
import sys
sys.path.insert(0,str(base/'runtime/board'))
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

def validate_events():
    rows=[]
    for d in (run/'events').iterdir():
        if not d.is_dir():continue
        ev=EventAccumulator(str(d),size_guidance={"scalars":0})
        ev.Reload()
        df=pd.read_csv(run/'capture'/d.name/'epochs.csv')
        for key in ('accuracy','loss','val_accuracy','val_loss','seconds'):
            series=ev.Scalars(key)
            assert [r.step for r in series]==df.epoch.tolist(),d
            np.testing.assert_allclose(df[key],[r.value for r in series],rtol=1e-5)
            rows.append(dict(run=d.name,metric=key,verified_epochs=len(df)))
    print('TensorBoard series checked',len(rows))
    pd.DataFrame(rows).to_csv(output/'tensorboard_checks.csv',index=False)
    return len(rows)

def package():
    report()
    assert validate_events()==30
    files={}
    def tree(folder,prefix):
        for f in folder.rglob('*'):
            if f.is_file():files[prefix+'/'+f.relative_to(folder).as_posix()]=f
    for p in (run/'figs_v7').glob('*.png'):
        shutil.copy2(p,plots/p.name)
    tree(plots,'images')
    for f in output.glob('*.csv'):files[f.name]=f
    files['V7.html']=output/'V7.html'
    for f in work.rglob('*'):
        if f.suffix in ('.keras','.csv','.json') or f.name in ['predictions.npz','norm.npz']:
            files['work_v7/'+f.relative_to(work).as_posix()]=f
    tree(run/'capture','capture')
    tree(run/'events','events')
    for name in ['gpu_train.log','gpu_train.err','score.log','score.err','cache.log']:
        files['logs/'+name]=base/name
    files['SOURCES.md']=base/'SOURCES.md'
    files['manifest.json']=run/'manifest.json'
    files['recordings.json']=base/'recordings.json'
    for name in ['unpack','run_real','board','cache_dev','gpu_model','gpu_train','score','plots','report','bundle']:
        files['scripts/'+name+'.py']=base/(name+'.py')
    for f in (base.parent/'Code5D').glob('*.py'):files['Code5D/'+f.name]=f
    files['logs/preparation.log']=output/'preparation.log'
    files['logs/preparation.log'].write_text((base/'full.log').read_text(encoding='utf-8-sig').split('2026-12-16 21:09:11 train')[0],encoding='utf8')
    readme="""# DSP501 · Nhóm 5D · V7

Mở V7.html để xem báo cáo ngoại tuyến. Bấm từng seed để xem mọi epoch. Các ảnh PNG trong images được vẽ từ số liệu thực. Thư mục events chứa sự kiện gốc để xem bằng TensorBoard. Chạy tensorboard --logdir events --host 127.0.0.1 --port 6006 trong thư mục đã giải nén nếu chưa có máy chủ. 

## Cách kiểm tra

- training.csv tổng hợp mốc chọn của 6 mô hình. epochs.csv ghi toàn bộ epoch, thời gian và bộ nhớ GPU. tensorboard_checks.csv ghi số điểm đã khớp với mỗi chuỗi.
- capture chứa checkpoint từng epoch, JSON và CSV. mixed là nhóm chính, control là đối chứng. Mô hình đã chọn ở work_v7 và work_v7/control đi kèm norm.npz riêng. Dùng đúng bộ chuẩn hóa cho từng nhóm.
- verified_models.csv ghi kết quả nạp lại trọng số và dự đoán trên dev. predictions.npz lưu nhãn, người nói và 126 mảng dự đoán. Tệp thoi_gian.csv đo bằng TensorFlow CPU. Biểu đồ trong images và bảng trong work_v7 bao gồm RQ1–RQ5.
- logs/preparation.log chỉ chứa khâu chuẩn bị dữ liệu và pilot của lần trước. Huấn luyện đã chạy mới từ đầu. Nhật ký huấn luyện và chấm điểm của lần GPU lần lượt là gpu_train.log và score.log. Tệp .err giữ cả thông báo thư viện, kể cả cảnh báo.
- Nguồn công khai và giới hạn xem SOURCES.md. Tệp âm thanh, đặc trưng tạm và môi trường Python không nằm trong gói này.

## Môi trường

Mã nguồn Code5D được lưu kèm để đối chiếu. Các script đã chạy nằm ở scripts. Dữ liệu đã chuẩn bị bằng các module V7 trong full/work_v7 ở máy gốc. cache_dev.py tính trước log-mel. gpu_model.py dùng cùng kiến trúc với model.py qua Keras trên PyTorch CUDA. gpu_train.py huấn luyện và score.py nạp lại mô hình, chọn bộ lọc trên dev, đánh giá test và gọi phép đo CPU riêng. Đường dẫn runtime là đường dẫn của máy chạy. Đây là gói kết quả, không kèm bộ cài hoặc toàn bộ dữ liệu đầu vào.
"""
    (output/'README.md').write_text(readme,encoding='utf8')
    files['README.md']=output/'README.md'
    checks=''.join(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n' for name,path in sorted(files.items()))
    archive=base/'DSP501-5D-V7-GPU.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED,compresslevel=3) as z:
        for name,path in sorted(files.items()):z.write(path,name)
        z.writestr('SHA256SUMS.txt',checks)
    with ZipFile(archive) as z:
        assert z.testzip() is None
        print(archive,len(z.namelist()),archive.stat().st_size)

if __name__=='__main__':package()
