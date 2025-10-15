import yaml, pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import welch
from scipy.integrate import trapezoid

cfg = yaml.safe_load(open("code/01_config.yaml"))
PROC = Path(cfg["processed_dir"]); FIG = Path(cfg["fig_dir"])/"results"; FIG.mkdir(parents=True, exist_ok=True)
fs = cfg["fs"]

def snr_db(x, fs):
    f,P = welch(x, fs=fs, nperseg=2048)
    sig = (f>=20)&(f<=450)
    noise = ((f<20)|(f>450))&(f<500)
    sp = np.trapezoid(P[sig], f[sig]); npow = np.trapezoid(P[noise], f[noise])
    return 10*np.log10(sp/(npow+1e-18)), sp, npow

# choose file (EDIT ME if desired)
pick = sorted(PROC.glob("*.csv"))[0]
df = pd.read_csv(pick)

raw = df["RF"].values
flt = df["RF_f"].values
SNR_raw, S_raw, N_raw = snr_db(raw, fs)
SNR_flt, S_flt, N_flt = snr_db(flt, fs)

impr = SNR_flt - SNR_raw
noise_red = (1 - N_flt/(N_raw+1e-18))*100

print(f"File: {pick.name}")
print(f"Raw SNR: {SNR_raw:.2f} dB | Filtered SNR: {SNR_flt:.2f} dB | Improvement: +{impr:.2f} dB")
print(f"Noise reduction: {noise_red:.1f}%")

# bar figure for slides
vals = [SNR_raw, SNR_flt]
plt.figure(figsize=(7,6))
bars = plt.bar(["Raw","Filtered"], vals)
for b,v in zip(bars,vals):
    plt.text(b.get_x()+b.get_width()/2, v+0.3, f"{v:.2f} dB", ha="center", fontsize=12)
plt.title("SNR Improvement (RF)"); plt.ylabel("SNR (dB)")
plt.tight_layout(); plt.savefig(FIG/"03_snr_bar.png", dpi=300)
