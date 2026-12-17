"""Generate the self-contained report from the actual data and verify all saved runs."""
from plots import run,work,output,plots,export,base
from pathlib import Path
import pandas as pd
import numpy as np
import json,html,shutil,base64,zipfile,hashlib
from sklearn.metrics import f1_score
from datetime import datetime
def read(file):
    return pd.read_csv(work/(file+'.csv'))
def pct(f):
    return f'{f:.2%}'.replace('.',',')
def fmt(f):
    return f'{f:.4f}'.replace('.',',')
names={'sach_inf':'Sạch',**{k+'_'+str(s):f'{v} {s} dB' for k,v in [('quat','Quạt'),('tv','TV')] for s in [10,0,-5]}}
def table(header,rows):
    return '<div class="overflow"><table><thead><tr>'+''.join('<th>'+str(h)+'</th>' for h in header)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(cell)+'</td>' for cell in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def img(f,alt):
    return '<img loading="lazy" alt="'+alt+'" src="data:image/png;base64,'+base64.b64encode(f.read_bytes()).decode()+'">'
def audit(hist):
    d=read('rq5_chi_tiet')
    assert len(d)==126 and len(read('tune'))==161 and len(read('mcnemar'))==14
    assert len(read('ket_qua_chi_tiet'))==63 and len(read('bang_tong_hop'))==21
    assert len(read('rq5_bang'))==21 and len(read('thoi_gian'))==3
    assert len(hist)==6 and len(read('verified_models'))==6
    with np.load(work/'predictions.npz') as pred, np.load(work/'test.npz') as dv:
        assert np.array_equal(pred['y'],dv['y'])
        for r in d.itertuples():
            key=('control|' if r.lan=='lan_1' else '')+f'{r.dieu_kien}|{r.method}|{r.seed}'
            value=f1_score(pred['y'],pred[key],average='macro',labels=range(8),zero_division=0)
            assert abs(value-r.macro_f1)<1e-9
    for r in hist.itertuples():
        folder=run/'capture'/f'{r.group}_s{r.seed}'
        path=work if r.group=='mixed' else work/'control'
        history=json.loads((path/'train_history.json').read_text())[str(r.seed)]
        raw=pd.read_csv(folder/'epochs.csv')
        for k,v in history.items():np.testing.assert_allclose(v,raw[k],atol=1e-8)
        for f in folder.glob('epoch_*.keras'):
            with zipfile.ZipFile(f) as z:assert z.testzip() is None
    print('Verified',hist.epochs.sum(),'epochs, six selected models and 126 prediction arrays.')

def report():
    export()
    hist=pd.read_csv(output/'training.csv')
    audit(hist)
    epochs=pd.read_csv(output/'epochs.csv')
    elapsed=epochs.wall_time.max()-epochs.wall_time.min()+epochs.iloc[0].seconds
    data=read('bang_tong_hop').set_index(['dieu_kien','method'])
    clean=data.loc[('sach_inf','P0'),'f1_tb']
    p=json.loads((work/'params.json').read_text())
    frames=read('meta')
    counts=frames.split.value_counts()
    text=['''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Nhóm 5D · V7 | Huấn luyện và kiểm thử DS-CNN</title>
    <style>body{margin:0;color:#142f49;background:#f3f7fa;font:16px/1.55 "Segoe UI",sans-serif}main{max-width:1100px;margin:auto;padding:22px}section,header{background:white;padding:clamp(15px,3.5vw,40px);margin:18px 0;border-radius:15px;box-shadow:0 2px 8px #122c4d0b}header{background:#112e48;color:white}h1{font-size:clamp(27px,4vw,42px);line-height:1.12;margin:18px 0}h2{margin:0 0 16px;font-size:26px}h3{color:#00796b;margin-top:25px}b{color:#087662}header b{color:#7ce9d5;letter-spacing:1.4px}.overflow{overflow:auto}table{border-collapse:collapse;font-size:14px;width:100%;font-variant-numeric:tabular-nums}th,td{padding:9px;text-align:right;white-space:nowrap}th{background:#173957;color:#fff}tr:nth-child(even){background:#eff5f8}td:first-child,th:first-child{text-align:left}img{max-width:100%;display:block;margin:18px auto}nav{display:flex;flex-wrap:wrap;gap:12px}a,summary{color:#026e6b;font-weight:600;cursor:pointer}details{margin:14px 0;padding:12px;background:#f7fafa;border-radius:10px}aside{padding:14px 20px;border-left:4px solid #cd713c;background:#fff7e9}small{color:#50657c}header p{color:#dee9f4}.cards{display:flex;flex-wrap:wrap;gap:24px;margin-top:22px}.cards div{display:grid}.cards strong{font-size:25px;color:#88eddb}nav a{padding:5px 10px} @media print{body{background:white}section,header{box-shadow:none;margin:0;break-before:page}header{break-before:auto}tr,img{break-inside:avoid}nav{display:none}*{print-color-adjust:exact}}</style>
    <main><header><b>DSP501 &nbsp; / &nbsp; NHÓM 5D &nbsp; / &nbsp; V7 &nbsp; / &nbsp; 17.12.2026</b>
    <h1>Nhận dạng lệnh mở và tắt<br>trong tiếng quạt và tiếng TV</h1>
    <p>DS-CNN · 8 lớp · 24.072 tham số · Keras trên PyTorch CUDA · RTX 5060 Laptop</p>''']
    text.append(f'''<div class="cards"><div><strong>6 mô hình</strong>2 nhóm × 3 seed</div><div><strong>{hist.epochs.sum()} epoch</strong>{int(elapsed//60)} phút {int(elapsed%60)} giây huấn luyện</div><div><strong>{counts['test']:,}</strong>mẫu kiểm thử</div><div><strong>{fmt(clean)}</strong>macro-F1 sạch P0</div></div></header>
    <nav><a href="#train">Huấn luyện</a><a href="#test">RQ1–2</a><a href="#error">RQ3</a><a href="#cpu">RQ4</a><a href="#compare">RQ5</a><a href="#source">Dữ liệu</a></nav>
    <section id="train"><h2>Huấn luyện và chọn trọng số</h2>
    <aside>Giọng nói thật từ vkyc-data. Bốn bản thu quạt và TV công khai thay thế bản ghi gốc của nhóm. Không dùng kết quả này để xác nhận số liệu V6.</aside>
    <p>Hai nhóm dùng cùng 4.904 mẫu train theo vị trí, nhãn và người nói. Nhóm chính thay 351/702 mẫu im lặng trong train bằng nhiễu thật. Nhóm đối chứng dùng toàn bộ im lặng nhân tạo. Cả hai giữ sạch các lệnh và dùng cùng tập dev, test.</p>
    <p>Adam, tốc độ học 0,001, batch 64. Mỗi mô hình chạy tối đa 40 epoch. Bỏ qua 10 epoch đầu, dừng sau 8 epoch không giảm loss dev. Cột “Chọn” ghi epoch có loss dev thấp nhất trong giai đoạn theo dõi.</p>''')
    text.append(table(['Nhóm','Seed','Đã chạy','Chọn','Acc train','Loss train','Acc dev','Loss dev','Đỉnh acc dev','Giây'],[
        ['Chính' if r.group=='mixed' else 'Đối chứng',r.seed,r.epochs,r.selected_epoch,pct(r.accuracy),fmt(r.loss),pct(r.val_accuracy),fmt(r.val_loss),pct(r.peak_dev),round(r.seconds,1)] for r in hist.itertuples()]))
    text.append('<p><small>Thời gian mỗi mô hình là tổng thời gian các epoch, không tính ghi tệp. Thời gian chung gồm lưu checkpoint và chuyển mô hình. Accuracy trên dev khác macro-F1 trên test.</small></p>')
    text.append(img(plots/'overview.png','Độ chính xác của sáu mô hình'))
    for r in hist.itertuples():
        name=f'{r.group}_s{r.seed}'
        text.append('<details><summary>'+('Nhóm chính' if r.group=='mixed' else 'Đối chứng')+f' · Seed {r.seed} · {r.epochs} epoch</summary>')
        text.append(img(plots/f'{name}.png',name))
        rows=epochs[(epochs.group==r.group)&(epochs.seed==r.seed)]
        text.append(table(['Epoch','Thời điểm','Train acc','Train loss','Dev acc','Dev loss','Giây'],[[f'<b>{a.epoch} ✓</b>' if a.epoch==r.selected_epoch else a.epoch,a.time,pct(a.accuracy),fmt(a.loss),pct(a.val_accuracy),fmt(a.val_loss),a.seconds] for a in rows.itertuples()]))
        text.append('</details>')
    text.append(f'''</section><section id="test"><h2>RQ1–2 · Ảnh hưởng của nhiễu và tiền xử lý</h2>
    <p>Điểm là macro-F1 trung bình ba seed trên tập test của nhóm chính. P0 giữ nguyên tín hiệu. P1 lọc Butterworth {p['P1']['band'][0]}–{p['P1']['band'][1]} Hz. P2 dùng phổ trừ với α = {p['P2']['alpha']} và β = {p['P2']['beta']}. Tham số được chọn theo điểm trung bình bảy điều kiện dev của seed 1.</p>''')
    rows=[]
    for cond,title in names.items():
        f=[data.loc[(cond,m),'f1_tb'] for m in ('P0','P1','P2')]
        rows.append([title]+[f'<b>{fmt(x)}</b>' if x==max(f) else fmt(x) for x in f]+[fmt(clean-f[0]),fmt(f[1]-f[0]),fmt(f[2]-f[0])])
    text.append(table(['Điều kiện','P0','P1','P2','Giảm P0 so với sạch','P1 − P0','P2 − P0'],rows))
    q0,q2,t0,t2=[data.loc[key] for key in [('quat_0','P0'),('quat_0','P2'),('tv_0','P0'),('tv_0','P2')]]
    text.append(f'<p>Ở 0 dB, phổ trừ nâng macro-F1 từ {fmt(q0.f1_tb)} lên {fmt(q2.f1_tb)} với quạt và từ {fmt(t0.f1_tb)} lên {fmt(t2.f1_tb)} với TV. P2 đạt điểm trung bình cao nhất ở cả sáu điều kiện nhiễu. Riêng quạt 10 dB, khoảng 95% của chênh lệch P2 so với P0 vẫn chứa 0.</p>')
    text.append(img(run/'figs_v7/f1_theo_snr.png','Macro-F1 theo SNR'))
    text.append('<details><summary>Khoảng 95% ghép cặp cho chênh lệch macro-F1</summary>'+table(['Điều kiện','Bộ lọc','Chênh lệch','Cận dưới','Cận trên'],[[names[c],m,fmt(r.f1_tb-data.loc[(c,"P0"),"f1_tb"]),fmt(r.delta_vs_P0_low),fmt(r.delta_vs_P0_high)] for (c,m),r in data.iterrows() if m!='P0'])+'</details>')
    text.append('<p><small>Bootstrap 1.000 lần theo người nói, từng mẫu im lặng là một nhóm riêng. Các seed được giữ cố định. McNemar chỉ xét đúng/sai ghép cặp ở seed 1. Các khoảng chưa hiệu chỉnh cho nhiều so sánh.</small></p></section>')
    text.append('<section id="error"><h2>RQ3 · Nhầm lệnh và phát nhầm</h2><p>Mỗi cặp hiển thị tỉ lệ mở → tắt và tắt → mở, theo thứ tự đó. Phát nhầm là tỉ lệ dự đoán một trong sáu lệnh khi chỉ có nền.</p>')
    detail=read('ket_qua_chi_tiet').groupby(['dieu_kien','method']).mean(numeric_only=True)
    text.append(f'<aside>Ở mức nhiễu tương ứng 0 dB, khi chỉ có tiếng quạt, P2 giảm phát nhầm từ {pct(q0.phat_nham)} xuống {pct(q2.phat_nham)}. Khi chỉ có tiếng TV, P2 lại tăng phát nhầm từ {pct(t0.phat_nham)} lên {pct(t2.phat_nham)}. Cần cân nhắc cả hai chỉ số khi chọn bộ lọc cho thiết bị.</aside>')
    text.append(table(['Điều kiện','Nhánh','TV','Điều hòa','Nhạc','Phát nhầm'],[[names[c],m]+[pct(r[f'mo_{v}->tat_{v}'])+' / '+pct(r[f'tat_{v}->mo_{v}']) for v in ['tivi','dieu_hoa','nhac']]+[pct(r.phat_nham_khi_im_lang)] for (c,m),r in detail.iterrows()]))
    for f in ['cm_quat_0dB','cm_tv_0dB','spec_ca_dung','spec_ca_sai']:
        if (run/f'figs_v7/{f}.png').exists():text.append(img(run/f'figs_v7/{f}.png',f))
    text.append('</section><section id="cpu"><h2>RQ4 · Thời gian trên CPU</h2><p>Trung bình 100 lần, từng mẫu 2 giây, batch 1 trên Intel Core i7-14650HX với TensorFlow CPU. Tổng gồm tiền xử lý, log-mel và suy luận qua model.predict. RTF bằng tổng thời gian chia cho 2 giây.</p>')
    text.append(table(['Nhánh','Tiền xử lý (ms)','Tổng (ms)','RTF'],[[r.method,fmt(r.tien_xu_ly_ms),fmt(r.tong_ms),fmt(r.RTF)] for r in read('thoi_gian').itertuples()]))
    text.append('<p>RTF của cả ba nhánh đều dưới 1. Phép đo chạy P0 trước, không tách chi phí khởi động và dùng các đoạn nhiễu khác nhau giữa các nhánh. Không thể kết luận rằng thêm bộ lọc giúp suy luận nhanh hơn.</p>')
    text.append('</section><section id="compare"><h2>RQ5 · Thay một nửa lớp im lặng bằng nhiễu thật</h2><p>Đối chứng → nhóm chính trong điều kiện P0. Bỏ sót là tỉ lệ lệnh bị nhận thành im lặng. Δ là macro-F1 nhóm chính trừ đối chứng. Bảng CSV chứa thêm P1 và P2.</p>')
    text.append(table(['Điều kiện','Macro-F1','Δ [khoảng 95%]','Phát nhầm','Bỏ sót'],[[names[r.dieu_kien],fmt(r.macro_f1_lan_1)+' → '+fmt(r.macro_f1_lan_2),fmt(r.f1_tang)+f' [{fmt(r.delta_low)}, {fmt(r.delta_high)}]',pct(r.phat_nham_lan_1)+' → '+pct(r.phat_nham_lan_2),pct(r.lenh_bi_bo_qua_lan_1)+' → '+pct(r.lenh_bi_bo_qua_lan_2)] for r in read('rq5_bang').itertuples() if r.method=='P0']))
    r=read('rq5_bang').query("method=='P0' and dieu_kien=='tv_0'").iloc[0]
    text.append(f'<aside>Ở TV 0 dB, thêm nhiễu thật khi huấn luyện giảm phát nhầm từ {pct(r.phat_nham_lan_1)} xuống {pct(r.phat_nham_lan_2)} ở P0, đồng thời tăng bỏ sót từ {pct(r.lenh_bi_bo_qua_lan_1)} lên {pct(r.lenh_bi_bo_qua_lan_2)}. Với quạt, cả ba mức SNR cho macro-F1 cao hơn nhóm đối chứng.</aside>')
    text.append(img(run/'figs_v7/rq5_so_sanh.png','So sánh hai nhóm ở P0'))
    text.append('</section><section id="source"><h2>Dữ liệu và giới hạn</h2><p>15.556 WAV thuộc 19 lệnh trong <a href="https://github.com/nmnhut/vkyc-data">vkyc-data</a>. Chọn 6 lệnh mục tiêu và 1.000 mẫu khác, loại 126 tệp, giữ 5.856 bản ghi và thêm 1.000 mẫu im lặng. Không có người nói trùng giữa các tập. Mỗi mẫu dùng 2 giây tín hiệu, 16 kHz, 198 khung × 40 dải mel.</p>')
    text.append(table(['Tập','Mẫu','Người nói'],[[k,int(counts[k]),int(frames[(frames.split==k)&(frames.speaker!='sil')].speaker.nunique())] for k in ('train','dev','test')]))
    text.append('''<p>Bản ghi dev và test chia đôi theo thời gian. Các đoạn trong cùng tập có thể chồng lấn vì nguồn nhiễu ngắn. Kết quả chỉ phản ánh các môi trường đã thử. Các bản MP3 được chuyển sang WAV mono, 16 kHz.</p>
    <p>Dev/test · <a href="https://freesound.org/people/unfa/sounds/170867/">Electric Fan 04 – unfa</a> (CC0, 61 s) và <a href="https://freesound.org/people/MihlaliPhuthuma/sounds/766171/">Living Room Tone – MihlaliPhuthuma</a> (CC BY-NC 4.0, 216 s).</p>
    <p>Train · <a href="https://freesound.org/people/Yuval/sounds/210098/">room big fan – Yuval</a> (CC0, 85 s) và <a href="https://freesound.org/people/Annerie/sounds/268129/">Living room ambiance with TV – Annerie</a> (CC BY 3.0, 27 s).</p></section></main></html>''')
    (output/'V7.html').write_text(''.join(text),encoding='utf8')
if __name__=='__main__': report()
