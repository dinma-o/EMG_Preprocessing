# 10_load_inspect.py — robust loader for SEMG_DB1 logs/txt
import re
import yaml
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Optional

BASE = Path(__file__).resolve().parents[1]
CFG_PATH = BASE / "code" / "01_config.yaml"
cfg = yaml.safe_load(open(CFG_PATH, "r"))
RAW = BASE / cfg["raw_dir"]
INTERIM = BASE / cfg["interim_dir"]
INTERIM.mkdir(parents=True, exist_ok=True)

ENCODINGS = ["utf-8", "latin1", "cp1252"]

# Heuristics: lines to ignore (headers/notes)
IGNORE_IF_CONTAINS = [
    "File Name:", "Channel 1:", "Channel 2:", "Channel 3:", "Channel 4:", "Channel 5:",
    "Digitals combined", "engineering units", "no filters", "values", "deg",
    "mV", "FX", "Muscle", "Segment", "Channel", "RF:", "BF:", "VM:", "ST:"
]

# Regex to detect a "numeric-ish" line fast
HAS_NUMBER = re.compile(r"[+-]?\d+[.,]?\d*(?:\s+|;|\t)[+-]?\d")

def read_text(path: Path) -> List[str]:
    last_err = None
    for enc in ENCODINGS:
        try:
            return path.read_text(encoding=enc, errors="ignore").splitlines()
        except Exception as e:
            last_err = e
            continue
    raise last_err

def normalize_line(s: str) -> str:
    # quick header filter
    if any(tag in s for tag in IGNORE_IF_CONTAINS):
        return ""
    # must contain some numbers separated by ws/; to be worth parsing
    if not HAS_NUMBER.search(s):
        return ""
    # normalize separators & decimals
    s = s.replace("\u00A0", " ")     # non-breaking space
    s = s.replace("\t", " ")
    s = s.replace(";", " ")
    # Convert decimal commas to dots (safe: we ignore non-numeric lines anyway)
    # Also collapse multiple spaces
    s = re.sub(r",(?=\d)", ".", s)   # 12,345 -> 12.345
    s = re.sub(r"\s+", " ", s.strip())
    return s

def try_float(tok: str) -> Optional[float]:
    try:
        return float(tok)
    except Exception:
        return None

def parse_file(path: Path) -> pd.DataFrame:
    lines = read_text(path)
    rows = []
    lens = {}
    for raw in lines:
        s = normalize_line(raw)
        if not s:
            continue
        toks = s.split(" ")
        # keep only tokens that parse as float
        nums = []
        for t in toks:
            v = try_float(t)
            if v is not None:
                nums.append(v)
        # we accept rows with at least 5 numeric columns
        if len(nums) >= 5:
            # keep first 6 (if present), else 5
            k = 6 if len(nums) >= 6 else 5
            row = nums[:k]
            rows.append(row)
            lens[k] = lens.get(k, 0) + 1

    if not rows:
        raise ValueError(f"{path.name}: no numeric rows parsed")

    # Choose dominant width (5 or 6) by majority vote
    width = 6 if lens.get(6, 0) >= lens.get(5, 0) else 5
    rows = [r[:width] for r in rows if len(r) >= width]

    df = pd.DataFrame(rows)
    if df.shape[1] == 5:
        df.columns = ["RF", "BF", "VM", "ST", "FX"]
    elif df.shape[1] == 6:
        df.columns = ["RF", "BF", "VM", "ST", "FX", "Event"]
    else:
        raise ValueError(f"{path.name}: unexpected column count {df.shape[1]} (wanted 5 or 6)")

    # Clean + reset
    df = df.apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)

    # Align FX length to EMG length if needed
    emg_len = len(df["RF"])
    fx_len  = len(df["FX"])
    if fx_len != emg_len:
        x_old = np.linspace(0, 1, fx_len)
        x_new = np.linspace(0, 1, emg_len)
        df["FX"] = np.interp(x_new, x_old, df["FX"].to_numpy())

    return df

def find_files() -> list[Path]:
    dirs = [RAW / "A_TXT", RAW / "N_TXT", RAW / "A_LOG", RAW / "N_LOG"]
    exts = ["*.txt","*.TXT","*.log","*.LOG"]
    files: list[Path] = []
    for d in dirs:
        if d.exists():
            for e in exts:
                files.extend(d.glob(e))
    return sorted(files)

if __name__ == "__main__":
    files = find_files()
    if not files:
        raise SystemExit(f"No .txt/.log files found under {RAW} (A/N _TXT/_LOG).")

    print(f"Found {len(files)} raw file(s).")
    ok, bad = 0, []

    for f in files:
        try:
            df = parse_file(f)
            out = INTERIM / (f.stem + ".csv")
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out, index=False)
            ok += 1
        except Exception as e:
            bad.append((f.name, str(e)))

    print(f"Saved {ok} harmonized CSV(s) to {INTERIM}")
    if bad:
        print("\nSkipped files (inspect manually):")
        for name, msg in bad[:20]:
            print(f"  - {name}: {msg}")
        if len(bad) > 20:
            print(f"  ... and {len(bad)-20} more")