"""Precompute the fixed validation inputs while the GPU environment is prepared."""
from pathlib import Path
import os,sys,time,json,itertools
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'Code5D'))
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import config as C
C.WORK=base/'full/work_v7'
from common import load_noise,make_condition,apply,load_split
from features import batch_logmel
from tune import conditions
import numpy as np
cache=base/'full/cache'
cache.mkdir(exist_ok=True)

def inputs():
    for name in ('train','dev'):
        with np.load(C.WORK/(name+'.npz')) as data:
            x,y=data['x'],data['y']
        def calc(x):
            return np.concatenate([batch_logmel(x[i:i+64].astype(np.float64)/32767) for i in range(0,len(x),64)])
        result=calc(x)
        np.save(cache/(name+'.npy'),result)
        if name=='train':
            result[y==C.CLASSES.index(C.SILENCE)]=calc(np.load(C.WORK/'silence_control.npy'))
            np.save(cache/'control.npy',result)
        print(name,len(y),result.shape,flush=True)

def candidates():
    return [('P1',{'band':b}) for b in C.BP_CANDIDATES]+[('P2',{'alpha':a,'beta':b}) for a,b in itertools.product(C.SS_ALPHA,C.SS_BETA)]

def dev():
    X,y,_=load_split('dev')
    noise=load_noise('dev')
    for k,(nz,snr) in enumerate(conditions()):
        signals=make_condition(X,y,noise,nz,snr,seed=100+k)
        for j,(method,p) in enumerate(candidates()):
            target=cache/f'dev_{k}_{j}.npy'
            if target.exists():continue
            start=time.time()
            features=np.concatenate([batch_logmel(apply(method,signals[i:i+64],p)) for i in range(0,len(y),64)])
            assert np.isfinite(features).all()
            temp=cache/'temp.npy'
            np.save(temp,features)
            temp.replace(target)
            print(k,j,method,p,round(time.time()-start,2),flush=True)
if __name__=='__main__':
    inputs()
    dev()
