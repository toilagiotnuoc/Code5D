"""Keras V7, torch CUDA backend, same layers, splits, LR and early stopping."""
import os,sys,time,hashlib,json,csv,gc,tempfile
from pathlib import Path
base=Path(__file__).resolve().parent
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="2",KERAS_BACKEND="torch",
                  KERAS_TORCH_DEVICE="cuda",MPLBACKEND="Agg",TF_CPP_MIN_LOG_LEVEL="2")
tempfile.tempdir=str(base/"tmp")
os.environ.update(TMP=tempfile.tempdir,TEMP=tempfile.tempdir)
sys.path[:0]=[str(base/"runtime/gpu"),str(base.parent/"Code5D")]
from board import EventFileWriter,Event,Summary
import config as C
import numpy as np
import torch
def stamp(*args):
    print(time.strftime("%Y-%m-%d %H:%M:%S"),*args,flush=True)
stamp(torch.__version__,torch.version.cuda,torch.cuda.is_available())
assert torch.cuda.is_available()
stamp(torch.cuda.get_device_name(),torch.cuda.get_device_capability(),torch.cuda.mem_get_info())
import keras
stamp("Keras",keras.__version__,keras.backend.backend())
run=base/"full"
work=run/"work_v7"
cache=run/"cache"
out=run/"capture"
out.mkdir(exist_ok=True)
manifest=json.loads((run/"manifest.json").read_text())
for name,sha in manifest["code"].items():
    assert hashlib.sha256((base.parent/"Code5D"/name).read_bytes()).hexdigest()==sha,name
from gpu_model import build_dscnn
def atomic(path,data):
    tmp=path.with_suffix(".new")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf8")
    tmp.replace(path)
def event(writer,row):
    writer.add_event(Event(wall_time=row['wall_time'],step=row['epoch'],
        summary=Summary(value=[Summary.Value(tag=k,simple_value=row[k])
        for k in ('accuracy','val_accuracy','loss','val_loss','seconds')])))
    writer.flush()

class Capture(keras.callbacks.Callback):
    def __init__(self,folder,rows,writer):
        super().__init__()
        self.folder,self.rows,self.writer=folder,rows,writer
    def on_epoch_begin(self,epoch,logs=None):
        self.start=time.monotonic()
    def on_epoch_end(self,epoch,logs=None):
        torch.cuda.synchronize()
        row=dict(epoch=epoch+1,seconds=round(time.monotonic()-self.start,3),
                 wall_time=time.time(),time=time.strftime("%Y-%m-%d %H:%M:%S"),
                 gpu_peak_MiB=round(torch.cuda.max_memory_allocated()/2**20,1),
                 **{k:float(v) for k,v in logs.items()})
        assert all(np.isfinite(v) for v in logs.values())
        self.rows.append(row)
        tmp=self.folder/"saving.keras"
        self.model.save(tmp)
        tmp.replace(self.folder/f"epoch_{epoch+1:02}.keras")
        atomic(self.folder/"epochs.json",self.rows)
        with (self.folder/"epochs.csv").open("w",newline="",encoding="utf8") as f:
            csvout=csv.DictWriter(f,fieldnames=row)
            csvout.writeheader()
            csvout.writerows(self.rows)
        event(self.writer,row)
        stamp(self.folder.name, f"epoch {epoch+1:02}/{C.EPOCHS}", " ".join(
            f"{k}={row[k]:.5f}" for k in ('loss','accuracy','val_loss','val_accuracy')),
            f"{row['seconds']} s | peak CUDA {row['gpu_peak_MiB']} MiB")

def fit(group,s,folder,x,y,v,vy):
    name=f"{group}_s{s}"
    directory=out/name
    directory.mkdir(exist_ok=True)
    file=directory/"epochs.json"
    rows=json.loads(file.read_text()) if file.exists() else []
    keras.backend.clear_session()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    keras.utils.set_random_seed(s)
    writer=EventFileWriter(str(run/"events"/name))
    model=build_dscnn(x.shape[1:],len(C.CLASSES)) if not rows else keras.models.load_model(directory/f"epoch_{len(rows):02}.keras")
    assert next(model.parameters()).is_cuda and model.count_params()==24072
    stamp("BEGIN",name,"device",next(model.parameters()).device,"resume",len(rows))
    if not rows and s==1:model.summary()
    stop=keras.callbacks.EarlyStopping(monitor="val_loss",patience=C.PATIENCE,
                  start_from_epoch=C.WARMUP_EPOCHS,restore_best_weights=True)
    finished=len(rows)>=C.EPOCHS
    if len(rows)>C.WARMUP_EPOCHS:
        best=min(rows[C.WARMUP_EPOCHS:],key=lambda r:r["val_loss"])
        wait=len(rows)-best["epoch"]
        finished=finished or wait>=C.PATIENCE
        begin=stop.on_train_begin
        def resume(logs=None):
            begin(logs)
            stop.best,stop.wait,stop.best_epoch=best["val_loss"],wait,best["epoch"]-1
            stop.best_weights=keras.models.load_model(directory/f"epoch_{best['epoch']:02}.keras",compile=False).get_weights()
        stop.on_train_begin=resume
    if not finished:
        model.fit(x,y,validation_data=(v,vy),epochs=C.EPOCHS,initial_epoch=len(rows),
                  batch_size=C.BATCH,callbacks=[stop,Capture(directory,rows,writer)],verbose=0)
    writer.close()
    best=min(rows[C.WARMUP_EPOCHS:],key=lambda r:r["val_loss"])
    import shutil
    shutil.copyfile(directory/f"epoch_{best['epoch']:02}.keras",folder/f"dscnn_s{s}.keras")
    stamp("SAVED",name,"epochs",len(rows),"best",best)
    return {k:[r[k] for r in rows] for k in ('loss','accuracy','val_loss','val_accuracy')}

def group_run(group):
    folder=work if group=="mixed" else work/"control"
    folder.mkdir(exist_ok=True)
    f=np.load(cache/("train.npy" if group=="mixed" else "control.npy"),mmap_mode="r")
    v=np.load(cache/"dev.npy",mmap_mode="r")
    y=np.load(work/"train.npz")["y"]
    vy=np.load(work/"dev.npz")["y"]
    mu,sd=f.mean(axis=(0,1)),f.std(axis=(0,1))+1e-6
    np.savez(folder/"norm.npz",mu=mu,sd=sd)
    x=((f-mu)/sd)[...,None]
    dev=((v-mu)/sd)[...,None]
    hist={}
    for s in C.TRAIN_SEEDS:
        hist[s]=fit(group,s,folder,x,y,dev,vy)
        atomic(folder/"train_history.json",hist)

for group in ["mixed","control"]:
    group_run(group)
atomic(work/"paired_train.json",dict(seeds=C.TRAIN_SEEDS,patience=C.PATIENCE,warmup=C.WARMUP_EPOCHS,
      epochs=C.EPOCHS,batch=C.BATCH,lr=C.LR,real_fraction=C.SIL_REAL_FRAC,
      gpu=torch.cuda.get_device_name(),keras=keras.__version__,torch=torch.__version__))
stamp("TRAINING COMPLETE")
