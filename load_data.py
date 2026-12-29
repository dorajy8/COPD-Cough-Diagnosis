"""Load the COPD cough dataset (WAV files inside a RAR archive)."""
import re
import subprocess
import warnings
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "Cough-COPD(CC).rar"
DATA_DIR = HERE / "data"
ROOT = DATA_DIR / "Cough-COPD(CC)"


def extract(archive=ARCHIVE, out_dir=DATA_DIR):
    """Unpack the archive once; does nothing if out_dir already exists.

    """
    out_dir = Path(out_dir)
    if out_dir.exists():
        return
    tmp = out_dir.with_name(out_dir.name + ".partial")
    tmp.mkdir()
    subprocess.run(["/usr/bin/bsdtar", "-xf", str(archive), "-C", str(tmp)], check=True)
    tmp.rename(out_dir)


def _read_wav(path):
    """wavfile.read, tolerating this dataset's known header fault.

    822 of the 853 headers overstate the data size by 44 bytes (0.2 ms).
    Any larger shortfall means a truncated file, so that raises.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rate, x = wavfile.read(path)
    for w in caught:
        m = re.search(r"finished at (\d+) bytes, expected (\d+) bytes", str(w.message))
        if not m or int(m[2]) - int(m[1]) != 44:
            raise ValueError(f"{path}: {w.message}")
    return rate, x


def load_audio(path, sr=16000):
    """Return (mono float32 samples in [-1, 1], sample rate). sr=None keeps 48 kHz."""
    rate, x = _read_wav(path)
    if x.dtype != np.int16:
        raise ValueError(f"expected 16-bit PCM, got {x.dtype}: {path}")
    x = x.astype(np.float32) / 32768
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr and sr != rate:
        g = gcd(sr, rate)
        x = resample_poly(x, sr // g, rate // g).astype(np.float32)
        rate = sr
    return x, rate


def build_index(root=ROOT):
    """One row per recording; split and label come from the folder names."""
    rows = []
    for p in sorted(Path(root).glob("*/*/*.wav")):
        rate, x = _read_wav(p)
        rows.append({
            "file": p.name,
            "split": p.parts[-3],
            "label": p.parts[-2],
            "sample_rate": rate,
            "channels": 1 if x.ndim == 1 else x.shape[1],
            "duration_s": len(x) / rate,
            "path": str(p),
        })
    if not rows:
        raise FileNotFoundError(f"no WAV files under {root}")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    extract()
    df = build_index()
    print(df.groupby(["split", "label"])["duration_s"].describe().round(2))
    x, sr = load_audio(df.path[0])
    print(f"\nExample: {df.file[0]} -> {x.shape[0]} samples at {sr} Hz")
