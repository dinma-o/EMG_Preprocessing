# 41_metrics_all.py — batch SNR over all processed files/channels
import yaml, pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import welch
from scipy.integrate import trapezoid

BASE = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(BASE / "code" / "01_config.yaml", "r"))
PROC = BASE / CFG.get("processed_dir", "data/SEMG_DB1/processed")
FIG  = BASE / CFG.get("fig_dir", "figures")
FIG.mkdir(parents=True, exist_ok=True)
(FIG / "results").mkdir(parents=True, exist_ok=True)

fs = int(CFG.get("fs", 1000))

def snr_db(x, fs):
    f, P = welch(x, fs=fs, nperseg=2048)
    sig   = (f >= 20) & (f <= 450)
    noise = ((f < 20) | (f > 450)) & (f < 500)
    sp   = trapezoid(P[sig],   f[sig])
    npow = trapezoid(P[noise], f[noise])
    return 10*np.log10(sp / (npow + 1e-18)), sp, npow

rows = []
csvs = sorted(PROC.glob("*.csv"))
if not csvs:
    raise SystemExit(f"No processed CSVs in {PROC}. Run 20_preprocess_semg.py first.")

channels = ["RF","BF","VM","ST"]

for c in csvs:
    df = pd.read_csv(c)
    for ch in channels:
        if ch not in df.columns: 
            continue
        raw = df[ch].values
        flt_col = f"{ch}_f"
        if flt_col not in df.columns:
            continue
        flt = df[flt_col].values

        snr_raw, s_raw, n_raw = snr_db(raw, fs)
        snr_flt, s_flt, n_flt = snr_db(flt, fs)
        rows.append({
            "file": c.name,
            "channel": ch,
            "snr_raw_db": snr_raw,
            "snr_filt_db": snr_flt,
            "snr_improvement_db": snr_flt - snr_raw,
            "noise_reduction_pct": (1 - (n_flt/(n_raw + 1e-18))) * 100.0
        })

res = pd.DataFrame(rows).sort_values(["snr_improvement_db"], ascending=False)
out_csv = FIG / "results" / "snr_summary.csv"
res.to_csv(out_csv, index=False)
print(f"Saved summary: {out_csv}")
print(res.head(10))

# Quick visual: best 12 improvements
top = res.head(12)
plt.figure(figsize=(10,6))
plt.barh(top["file"] + " • " + top["channel"], top["snr_improvement_db"])
plt.xlabel("SNR Improvement (dB)")
plt.title("Top SNR Improvements across Files/Channels")
plt.gca().invert_yaxis()
plt.tight_layout()
out_fig = FIG / "results" / "04_top_improvements.png"
plt.savefig(out_fig, dpi=300)
print(f"Saved: {out_fig}")