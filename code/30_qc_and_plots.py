import yaml, pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import welch, butter, iirnotch, freqz

cfg = yaml.safe_load(open("code/01_config.yaml"))
PROC = Path(cfg["processed_dir"])
FIG = Path(cfg["fig_dir"]); (FIG/"raw").mkdir(parents=True, exist_ok=True)
(FIG/"filters").mkdir(exist_ok=True); (FIG/"results").mkdir(exist_ok=True)

fs = cfg["fs"]; mains=cfg["mains_freq"]

# pick one processed file for figures (EDIT ME if you want a specific one)
pick = sorted(PROC.glob("*.csv"))[0]
df = pd.read_csv(pick)

# --- Time-domain before/after (Rectus Femoris) ---
N = min(10000, len(df))
t = np.arange(N)/fs
plt.figure(figsize=(12,6))
plt.subplot(2,1,1); plt.plot(t, df["RF"][:N], linewidth=0.6); plt.title("Raw RF (first 10 s)")
plt.subplot(2,1,2); plt.plot(t, df["RF_f"][:N], linewidth=0.6); plt.title("Filtered RF (first 10 s)")
plt.xlabel("Time (s)")
plt.tight_layout(); plt.savefig(FIG/"results/01_time_raw_vs_filtered.png", dpi=300)

# --- PSD comparison ---
f_raw, Pxx_raw = welch(df["RF"][:N], fs=fs, nperseg=2048)
f_flt, Pxx_flt = welch(df["RF_f"][:N], fs=fs, nperseg=2048)
plt.figure(figsize=(12,6))
plt.semilogy(f_raw, Pxx_raw, label="Raw")
plt.semilogy(f_flt, Pxx_flt, label="Filtered")
plt.axvline(mains, linestyle="--"); plt.axvspan(20, 450, alpha=0.1)
plt.xlim(0, 500); plt.legend(); plt.title("PSD: Raw vs Filtered (RF)")
plt.tight_layout(); plt.savefig(FIG/"results/02_psd_raw_vs_filtered.png", dpi=300)

# --- Filter magnitude responses (for slide 4) ---
b_hp,a_hp = butter(4, 20/(fs/2), btype="high")
b_lp,a_lp = butter(4, 450/(fs/2), btype="low")
b_n,a_n = iirnotch(mains/(fs/2), 30)
for (b,a,name) in [(b_hp,a_hp,"highpass_20"),
                   (b_n,a_n,"notch_60"),
                   (b_lp,a_lp,"lowpass_450")]:
    w,h = freqz(b,a, worN=4096, fs=fs)
    plt.figure(figsize=(10,4)); plt.plot(w, 20*np.log10(np.abs(h)+1e-12))
    plt.title(f"{name} magnitude response"); plt.xlabel("Hz"); plt.ylabel("dB"); plt.xlim(0,500)
    plt.tight_layout(); plt.savefig(FIG/f"filters/{name}.png", dpi=300)
print("Figures saved in figures/results and figures/filters")
