"""Export all completed training curves and per-epoch metric tables."""
from pathlib import Path
import json, os
os.environ['MPLBACKEND']='Agg'
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,MaxNLocator
import numpy as np
base=Path(__file__).resolve().parent
run=base/'full'
work=run/'work_v7'
output=run/'results'
plots=output/'images'
plots.mkdir(exist_ok=True,parents=True)
ink='#152E49'
muted='#50657C'
teal='#007F76'
orange='#CC5424'
plt.rcParams.update({'figure.facecolor':'white','font.family':'DejaVu Sans','text.color':ink,
                     'axes.labelcolor':muted,'axes.titlecolor':ink,'xtick.color':muted,'ytick.color':muted,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#CEDBE3'})
def finish(fig,name):
    fig.savefig(plots/name,facecolor='white',dpi=145)
    plt.close(fig)
def label(group):
    return 'V7 · 50% im lặng từ nhiễu thật' if group=='mixed' else 'Đối chứng · 100% im lặng nhân tạo'
def curves(group,s,df,best):
    fig,axs=plt.subplots(1,2,figsize=(12.8,5.7))
    fig.subplots_adjust(left=.075,right=.975,bottom=.21,top=.73,wspace=.19)
    fig.text(.048,.924,'DSP501     /     NHÓM 5D                                         DS-CNN      •      RTX 5060 LAPTOP      /      CUDA',fontsize=10,color=teal,weight='bold')
    fig.text(.048,.83,f'{label(group)}     /     Seed {s}',fontsize=19,weight='bold')
    for ax,metric,t in zip(axs,['accuracy','loss'],['Độ chính xác','Hàm mất mát']):
        ax.set_title(t,loc='left',weight='bold')
        ax.axvspan(1,10,color='#EFF4F7',zorder=0)
        ax.grid(axis='y',lw=.6,color='#D4DFE5')
        ax.set_axisbelow(True)
        for prefix,c,desc in [('',''+teal,'Train'),('val_',orange,'Dev')]:
            ax.plot(df.epoch,df[prefix+metric],lw=2.2,color=c,label=desc)
        ax.axvline(best.epoch,color=ink,ls=':',lw=1.3)
        ax.scatter(best.epoch,best['val_'+metric],s=60,edgecolor='white',color=orange,zorder=4)
        ax.set_xlabel('Epoch')
        ax.set_xlim(1,len(df))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=9))
        ax.legend(loc='lower right' if metric=='accuracy' else 'upper right',frameon=False)
        ax.set_ylim(bottom=0)
        if metric=='accuracy':
            ax.set_ylim(0,1.04)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.text(.048,.086,f'Chọn epoch {int(best.epoch)} / {len(df)}     •     Accuracy dev {best.val_accuracy:.2%}     •     Loss dev {best.val_loss:.4f}',fontsize=12,weight='bold')
    fig.text(.048,.035,'Vùng xám đánh dấu 10 epoch khởi động. Đường chấm đánh dấu epoch có loss dev thấp nhất sau khởi động.',fontsize=10,color=muted)
    finish(fig,f'{group}_s{s}.png')

def epoch_table(group,s,df,best):
    for idx in range(0,len(df),20):
        page=df.iloc[idx:idx+20]
        fig=plt.figure(figsize=(11,8))
        fig.text(.055,.94,'NHÓM 5D     /     V7      •      NHẬT KÝ HUẤN LUYỆN',fontsize=11,weight='bold',color=teal)
        fig.text(.055,.875,f'{label(group)}   /   Seed {s}',fontsize=17,weight='bold')
        fig.text(.055,.835,f'Epoch {idx+1}–{idx+len(page)} trong {len(df)}     •     Đã chọn epoch {int(best.epoch)} theo loss dev',fontsize=10,color=muted)
        ax=fig.add_axes([.05,.075,.90,.73])
        ax.axis('off')
        vals=[[int(r.epoch),r.time[-8:],f'{r.seconds:.2f}',f'{r.accuracy:.3%}',f'{r.loss:.5f}',f'{r.val_accuracy:.3%}',f'{r.val_loss:.5f}'] for r in page.itertuples()]
        h=(len(vals)+1)/21
        tab=ax.table(cellText=vals,colLabels=['Epoch','Giờ máy','Giây','Acc train','Loss train','Acc dev','Loss dev'],
                     cellLoc='center',bbox=[0,1-h,1,h])
        tab.auto_set_font_size(False)
        tab.set_fontsize(10)
        for (i,j),cell in tab.get_celld().items():
            cell.set_linewidth(0)
            cell.set_facecolor(ink if i==0 else '#C8F1E8' if idx+i==best.epoch else '#EFF5F7' if i%2 else 'white')
            cell.get_text().set_color('white' if not i else ink)
            if not i or idx+i==best.epoch:cell.get_text().set_weight('bold')
        fig.text(.055,.035,'Nguồn: dữ liệu ghi sau từng epoch bằng Keras trên PyTorch CUDA. Thời gian tính bằng giây, chưa bao gồm lưu checkpoint.',fontsize=9,color=muted)
        finish(fig,f'{group}_s{s}_epochs_{idx+1:02}.png')

def overview(allrows):
    fig,axs=plt.subplots(2,3,figsize=(12,6.1))
    fig.subplots_adjust(top=.76,left=.075,right=.975,bottom=.135,hspace=.42,wspace=.14)
    fig.text(.05,.925,'DSP501    /    NHÓM 5D     +     V7',color=teal,weight='bold',fontsize=10)
    fig.text(.05,.85,'Độ chính xác của sáu mô hình DS-CNN',weight='bold',fontsize=18)
    fig.text(.72,.865,'━  Train',color=teal,weight='bold',fontsize=11)
    fig.text(.83,.865,'━  Dev',color=orange,weight='bold',fontsize=11)
    for i,df in enumerate(allrows):
        ax=axs.flat[i]
        row=df.iloc[10:].sort_values('val_loss').iloc[0]
        title=('V7' if row.group=='mixed' else 'Đối chứng')+f' · Seed {row.seed}'
        ax.set_title(title,loc='left',fontsize=11,weight='bold',pad=7)
        ax.set_title(f'{row.val_accuracy:.2%}',loc='right',fontsize=11,weight='bold',color=orange,pad=7)
        ax.axvspan(1,10,color='#EFF4F7')
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#D1DDE5',lw=.6)
        ax.plot(df.epoch,df.accuracy,lw=1.8,color=teal)
        ax.plot(df.epoch,df.val_accuracy,lw=1.6,color=orange)
        ax.scatter(row.epoch,row.val_accuracy,s=54,edgecolor='white',color=orange,zorder=5)
        ax.set_xlim(1,40)
        ax.set_ylim(0,1.05)
        ax.set_xticks([1,10,20,30,40])
        ax.set_yticks([0,.25,.50,.75,1])
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.tick_params(labelsize=8,labelleft=i%3==0)
    fig.text(.05,.036,'Trục ngang là epoch. Chấm màu cam và số góc phải ghi accuracy dev tại epoch được chọn theo loss dev.',fontsize=10,color=muted)
    finish(fig,'overview.png')

def export():
    allrows=[]
    summary=[]
    for group in ['mixed','control']:
        folder=work if group=='mixed' else work/'control'
        for s in [1,2,3]:
            if not (folder/f'dscnn_s{s}.keras').exists():continue
            directory=run/'capture'/f'{group}_s{s}'
            df=pd.read_csv(directory/'epochs.csv')
            assert list(df.epoch)==list(range(1,len(df)+1))
            assert len(list(directory.glob('epoch_*.keras')))==len(df)
            best=df.iloc[10:].sort_values('val_loss').iloc[0]
            assert (folder/f'dscnn_s{s}.keras').read_bytes()==(directory/f'epoch_{int(best.epoch):02}.keras').read_bytes()
            allrows.append(df.assign(group=group,seed=s))
            summary.append(dict(group=group,seed=s,epochs=len(df),selected_epoch=int(best.epoch),accuracy=best.accuracy,loss=best.loss,
                                val_accuracy=best.val_accuracy,val_loss=best.val_loss,peak_dev=df.val_accuracy.max(),seconds=df.seconds.sum()))
            curves(group,s,df,best)
            epoch_table(group,s,df,best)
    if allrows:
        if len(allrows)==6:overview(allrows)
        pd.concat(allrows).to_csv(output/'epochs.csv',index=False)
        pd.DataFrame(summary).to_csv(output/'training.csv',index=False)
        print(pd.DataFrame(summary).round(4).to_string(index=False))
if __name__=='__main__':
    export()
