"""V7 paired evaluation with shared log-mel features and a separate CPU timing run."""
import os,sys,time,subprocess,json,tempfile,weakref
from pathlib import Path
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/"Code5D"))
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="2",MPLBACKEND="Agg",
                  TF_CPP_MIN_LOG_LEVEL="2",TF_NUM_INTRAOP_THREADS="8",TF_NUM_INTEROP_THREADS="2")
tempfile.tempdir=str(base/"tmp")
os.environ.update(TMP=tempfile.tempdir,TEMP=tempfile.tempdir)
import config as C
run=base/"full"
C.WORK=work=run/"work_v7"
C.FIG=run/"figs_v7"
cache=run/"cache"
import numpy as np
import pandas as pd
import evaluate,rq5,tune,common
from features import batch_logmel
def stamp(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"),*a,flush=True)

def cpu():
    import tensorflow as tf
    assert not tf.config.list_physical_devices("GPU")
    stamp("RQ4 CPU",tf.__version__)
    m=tf.keras.models.load_model(work/"dscnn_s1.keras",compile=False)
    stats=np.load(work/"norm.npz")
    def predict(x):
        f=common.normalize(batch_logmel(x),(stats["mu"],stats["sd"]))
        return m.predict(f,verbose=0).argmax(axis=1)
    x,y,_=common.load_split("test")
    params=json.loads((work/"params.json").read_text())
    timings=evaluate.timing(predict,x,params)
    print(timings)
    timings.to_csv(work/"thoi_gian_cpu.csv",index=False)

def score():
    os.environ.update(KERAS_BACKEND="torch",KERAS_TORCH_DEVICE="cuda")
    sys.path.insert(0,str(base/"runtime/gpu"))
    import keras,torch
    from cache_dev import candidates
    assert torch.cuda.is_available()
    stamp("GPU inference",torch.cuda.get_device_name())
    memo={}
    def logmel_once(x):
        if memo.get('ref') is None or memo['ref']() is not x:
            memo.update(ref=weakref.ref(x),value=batch_logmel(x))
        return memo['value']
    def load(folder,s):
        m=keras.models.load_model(folder/f"dscnn_s{s}.keras",compile=False)
        assert next(m.parameters()).is_cuda
        stats=np.load(folder/"norm.npz")
        mu,sd=stats["mu"],stats["sd"]
        @torch.no_grad()
        def logits(f):
            x=common.normalize(f,(mu,sd))
            return torch.cat([m(torch.as_tensor(x[i:i+64],device='cuda'),training=False)
                              for i in range(0,len(x),64)]).cpu().numpy()
        return logits
    def wait_file(p):
        start=time.time()
        while not p.exists():
            if time.time()-start>2700:raise TimeoutError(str(p))
            time.sleep(5)
    wait_file(work/"dscnn_s1.keras")
    model=load(work,1)
    dev_y=np.load(work/"dev.npz")["y"]
    rows=[]
    for k,(noise,snr) in enumerate(tune.conditions()):
        for j,(method,params) in enumerate(candidates()):
            path=cache/f"dev_{k}_{j}.npy"
            wait_file(path)
            scores=model(np.load(path))
            f1=common.macro_f1(dev_y,scores.argmax(axis=1))
            rows.append(dict(method=method,params=json.dumps(params),noise=noise or "sach",snr=snr,f1=f1))
            stamp("dev",k,j,method,params,noise,snr,round(f1,5))
        pd.DataFrame(rows).to_csv(work/"tune.csv",index=False)
    assert len(rows)==161
    best=pd.DataFrame(rows).groupby(["method","params"]).f1.mean().reset_index()
    best.to_csv(work/"tune_means.csv",index=False)
    chosen={m:json.loads(best[best.method==m].sort_values("f1").iloc[-1].params) for m in ["P1","P2"]}
    chosen["P0"]={}
    (work/"params.json").write_text(json.dumps(chosen,indent=1))
    stamp("DEV COMPLETE",chosen)
    wait_file(work/"paired_train.json")
    validation=[]
    groups=[]
    from scipy.special import log_softmax
    for group,folder in [('mixed',work),('control',work/'control')]:
        predictions={}
        for s in C.TRAIN_SEEDS:
            logits=load(folder,s)
            z=logits(np.load(cache/"dev.npy"))
            acc=np.mean(z.argmax(1)==dev_y)
            loss=-log_softmax(z,axis=1)[np.arange(len(dev_y)),dev_y].mean()
            epochs=pd.read_csv(run/f'capture/{group}_s{s}/epochs.csv')
            row=epochs.iloc[C.WARMUP_EPOCHS:].sort_values("val_loss").iloc[0]
            stamp("reloaded",group,s,acc,loss,"expected",row.val_accuracy,row.val_loss)
            assert abs(row.val_accuracy-acc)<.002 and abs(row.val_loss-loss)<.002
            validation.append(dict(group=group,seed=s,epochs=len(epochs),selected_epoch=int(row.epoch),
                 train_accuracy=row.accuracy,train_loss=row.loss,val_accuracy=acc,val_loss=loss,
                 peak_val_accuracy=epochs.val_accuracy.max(),seconds=epochs.seconds.sum()))
            predictions[s]=lambda x,fn=logits:fn(logmel_once(x)).argmax(axis=1)
        groups.append(predictions)
    pd.DataFrame(validation).to_csv(work/"verified_models.csv",index=False)
    def cpu_timing(*_):
        stamp("Starting independent CPU test")
        subprocess.run(["D:/Python/pythoncore-3.14-64/python.exe","-u",str(Path(__file__).resolve()),"cpu"],
                       check=True,env={k:v for k,v in os.environ.items() if k not in ("KERAS_BACKEND","KERAS_TORCH_DEVICE")})
        return pd.read_csv(work/"thoi_gian_cpu.csv")
    evaluate.timing=cpu_timing
    evaluate.main(*groups)
    rq5.main()
    stamp("SCORE COMPLETE")

if __name__=="__main__":
    if sys.argv[1:] == ["cpu"]:cpu()
    else:score()
