import yaml, pandas as pd, numpy as np
from pathlib import Path
from scipy.signal import butter, iirnotch, filtfilt

cfg = yaml.safe_load(open("code/01_config.yaml"))
INTERIM = Path(cfg["interim_dir"])
PROC = Path(cfg["processed_dir"]); PROC.mkdir(parents=True, exist_ok=True)

fs = cfg["fs"]; hp=cfg["hp_cutoff"]; lp=cfg["lp_cutoff"]
env_lp = cfg["env_lp"]; mains=cfg["mains_freq"]; q=cfg["q_notch"]; harms=cfg["notch_harmonics"]

def b_lp(c): return butter(4, c/(fs/2), btype="low")
def b_hp(c): return butter(4, c/(fs/2), btype="high")

def notch_all(x):
    y = x
    for k in range(1, harms+1):
        f = mains*k
        if f < fs/2:
            b,a = iirnotch(f/(fs/2), q)
            y = filtfilt(b,a,y)
    b0,a0 = iirnotch(mains/(fs/2), q)
    return filtfilt(b0,a0,y)

bhp,ahp = b_hp(hp)
blp,alp = b_lp(lp)
benv,aenv = b_lp(env_lp)

def preprocess_df(df):
    out = df.copy()
    for ch in ["RF","BF","VM","ST"]:
        x = out[ch].astype(float).values
        x = filtfilt(bhp,ahp,x)
        x = notch_all(x)
        x = filtfilt(blp,alp,x)
        env = filtfilt(benv,aenv,np.abs(x))
        # z-scores
        z  = (x - x.mean())/(x.std()+1e-12)
        zv = (env - env.mean())/(env.std()+1e-12)
        out[f"{ch}_f"] = x
        out[f"{ch}_env"] = env
        out[f"{ch}_z"] = z
        out[f"{ch}_env_z"] = zv
    return out

if __name__ == "__main__":
    csvs = sorted(INTERIM.glob("*.csv"))
    for c in csvs:
        df = pd.read_csv(c)
        proc = preprocess_df(df)
        proc.to_csv(PROC/c.name, index=False)
    print(f"Processed files written to {PROC}")
