"""Run the unmodified V7 modules against public recordings in this folder."""
from pathlib import Path
import os, sys, tempfile, time, json, hashlib

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parent / "Code5D"))
os.environ.update(OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg", TF_CPP_MIN_LOG_LEVEL="2")
temp = base / "tmp"
temp.mkdir(exist_ok=True)
tempfile.tempdir = str(temp)
os.environ.update(TMP=str(temp), TEMP=str(temp))
import numpy as np
import pandas as pd
import config as C
from audio_io import read_wav

mode = sys.argv[1]
assert mode in ('pilot', 'full')
C.RAW_DIR = base / "recordings"
C.NOISE_DIR = base / "noise"
run = base / mode
run.mkdir(exist_ok=True)
C.WORK, C.FIG = run / "work_v7", run / "figs_v7"
C.FIG.mkdir(exist_ok=True)
import prepare_data, figures, pilot, train, tune, evaluate, rq5
def stamp(label):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), label, flush=True)

stamp(mode)
paths = list(C.RAW_DIR.glob("*/*.wav"))
classes = sorted(set(p.parent.name for p in paths))
print("classes", classes, "wavs", len(paths))
if mode == 'full':
    assert len(classes) == 19
noise_hashes = {}
for name in ("quat", "tv", "quat_train", "tv_train"):
    path = C.NOISE_DIR / (name + ".wav")
    x = read_wav(path)
    print(name, "seconds", len(x)/C.FS, "RMS", np.sqrt(np.mean(x*x)), "peak", abs(x).max())
    assert np.isfinite(x).all() and len(x)>C.FS*6 and np.std(x)>0
    noise_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
assert len(set(noise_hashes.values()))==4
manifest = dict(classes=classes, files=len(paths), noise=noise_hashes, seeds=C.TRAIN_SEEDS,
                epochs=C.EPOCHS, batch=C.BATCH, split=C.SPLIT, seed=C.SEED,
                code={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (base.parent/"Code5D").glob("*.py")})
(run/"manifest.json").write_text(json.dumps(manifest,indent=2))
figures.block_diagram()
figures.butterworth_response()
prepare_data.main()
df = pd.read_csv(C.WORK/"meta.csv",dtype={"speaker":str})
speech = df[df.label != C.SILENCE]
assert speech.groupby("speaker").split.nunique().max()==1
assert (pd.crosstab(df.label, df.split)>0).all().all()
print("speaker overlap = 0")
stamp("pilot")
pilot.main()
if mode=='full':
    for module in (train,tune,evaluate,rq5):
        stamp(module.__name__)
        module.main()
stamp("DONE")
