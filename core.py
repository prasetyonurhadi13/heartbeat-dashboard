"""Pipeline analisis: sama dengan notebook (preprocessing, MFCC, DTW, fitur ringkas)."""
from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from numba import njit
from scipy.signal import butter, sosfiltfilt, hilbert, find_peaks
from scipy.spatial.distance import cdist

# ----------------------------- parameter (identik dengan notebook) -----------------------------
SEED = 42
SR = 4000
BAND_HZ = (25, 400)
MAX_SEC = 5.0
N_FFT, HOP = 256, 64
N_MELS, N_MFCC = 20, 13
FMIN, FMAX = 20, 800
MAX_PER_CLASS = 40
CLASS_ORDER = ["normal", "murmur", "extrahls", "extrastole", "artifact"]

CLASS_INFO = {
    "normal":     "Bunyi S1 (lub) dan S2 (dub) jelas, ritme teratur.",
    "murmur":     "Desis akibat turbulensi aliran darah di antara S1–S2 atau S2–S1.",
    "extrahls":   "Bunyi jantung tambahan (mis. gallop S3/S4) di samping S1 dan S2.",
    "extrastole": "Denyut prematur sehingga ritme tidak teratur.",
    "artifact":   "Bukan detak jantung (gesekan, suara sekitar, dsb.).",
}


# ----------------------------- lokasi dataset -----------------------------
def find_data_dir(user_path: str | None = None) -> str | None:
    """Urutan: input pengguna -> env HEARTBEAT_DIR -> ./data -> kagglehub (jika tersedia)."""
    cands = [user_path, os.environ.get("HEARTBEAT_DIR"), str(Path(__file__).parent / "data")]
    for c in cands:
        if c and Path(c).exists() and any(Path(c).rglob("*.wav")):
            return str(c)
    try:
        import kagglehub
        return kagglehub.dataset_download("kinguistics/heartbeat-sounds")
    except Exception:
        return None


def parse_label(stem: str):
    s = stem.lower()
    if "unlabel" in s:
        return "unlabelled", False
    for k in CLASS_ORDER:
        if k in s:
            return k, ("noisy" in s)
    return "unlabelled", False


def scan_dataset(data_dir: str) -> pd.DataFrame:
    rows = []
    for p in sorted(Path(data_dir).rglob("*.wav")):
        parts = [x.lower() for x in p.parts]
        set_name = "set_a" if "set_a" in parts else "set_b" if "set_b" in parts else "unknown"
        label, noisy = parse_label(p.stem)
        try:
            info = sf.info(str(p))
            dur, sr0, ok = info.duration, info.samplerate, True
        except Exception:
            dur, sr0, ok = np.nan, np.nan, False
        rows.append(dict(path=str(p), file=p.name, set_name=set_name, label=label,
                         noisy=noisy, duration=dur, sr0=sr0, ok=ok))
    return pd.DataFrame(rows)


def make_subset(df: pd.DataFrame, per_class: int = MAX_PER_CLASS) -> pd.DataFrame:
    """Subset seimbang yang sama dengan notebook (sampel acak per kelas, SEED tetap)."""
    labeled = df[df["label"].isin(CLASS_ORDER) & df["ok"]]
    sub = pd.concat([g.sample(min(len(g), per_class), random_state=SEED)
                     for _, g in labeled.groupby("label")])
    sub["label"] = pd.Categorical(sub["label"], categories=CLASS_ORDER, ordered=True)
    sub = sub.sort_values(["label", "file"]).reset_index(drop=True)
    sub["label"] = sub["label"].astype(str)
    return sub


# ----------------------------- preprocessing & fitur -----------------------------
def bandpass(y, lo=BAND_HZ[0], hi=BAND_HZ[1], order=4):
    sos = butter(order, [lo, hi], btype="band", fs=SR, output="sos")
    return sosfiltfilt(sos, y)


def pick_window(y, sec=MAX_SEC):
    n = int(sec * SR)
    if len(y) <= n:
        return y
    cs = np.concatenate([[0.0], np.cumsum(np.abs(y))])
    start = int(np.argmax(cs[n:] - cs[:-n]))
    return y[start:start + n]


def preprocess_signal(y):
    y = y - np.mean(y)
    y = bandpass(y)
    y = pick_window(y)
    return y / (np.max(np.abs(y)) + 1e-9)


def load_raw(path_or_buf, dur=None):
    y, _ = librosa.load(path_or_buf, sr=SR, mono=True, duration=dur)
    return y


def preprocess_file(path_or_buf):
    return preprocess_signal(load_raw(path_or_buf))


def mfcc_raw(sig, n_mfcc=N_MFCC):
    M = librosa.feature.mfcc(y=sig, sr=SR, n_mfcc=n_mfcc, n_fft=N_FFT, hop_length=HOP,
                             n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    return M.T


def cmn(M):
    return M - M.mean(axis=0)


def spectrogram_db(sig):
    S = np.abs(librosa.stft(sig, n_fft=N_FFT, hop_length=HOP))
    return librosa.amplitude_to_db(S, ref=np.max)


def to_wav_bytes(sig, sr=SR, upsample_to=8000):
    """Audio hasil preprocessing -> WAV 16-bit. Di-upsample agar kompatibel di semua browser."""
    if upsample_to and sr != upsample_to:
        sig = librosa.resample(sig, orig_sr=sr, target_sr=upsample_to)
        sr = upsample_to
    buf = io.BytesIO()
    sf.write(buf, np.clip(sig, -1, 1), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# ----------------------------- DTW dari nol (sama dengan notebook) -----------------------------
@njit(cache=True)
def accumulate_cost(C, radius):
    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    r = radius
    if r >= 0:
        need = int(np.ceil(max(n / m, m / n)))
        if r < need:
            r = need
    for i in range(1, n + 1):
        if r >= 0:
            c = int(round(i * m / n))
            lo = max(1, c - r)
            hi = min(m, c + r)
        else:
            lo = 1
            hi = m
        for j in range(lo, hi + 1):
            best = min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
            D[i, j] = C[i - 1, j - 1] + best
    return D


def dtw_distance(A, B, radius=-1):
    D = accumulate_cost(cdist(A, B), radius)
    return D[-1, -1] / (A.shape[0] + B.shape[0])


def dtw_path(A, B, radius=-1):
    C = cdist(A, B)
    D = accumulate_cost(C, radius)
    i, j = A.shape[0], B.shape[0]
    path = [(i - 1, j - 1)]
    while (i, j) != (1, 1):
        cand = [(D[i - 1, j - 1], i - 1, j - 1), (D[i - 1, j], i - 1, j), (D[i, j - 1], i, j - 1)]
        _, i, j = min(cand, key=lambda t: t[0])
        path.append((i - 1, j - 1))
    return path[::-1], D, C


def lockstep(a, b):
    T = min(len(a), len(b))
    return float(np.linalg.norm(a[:T] - b[:T], axis=1).mean())


def dtw_to_many(query, refs, radius=-1):
    return np.array([dtw_distance(query, r, radius) for r in refs])


def pairwise_dtw(feats, radius=-1, progress=None):
    n = len(feats)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = dtw_distance(feats[i], feats[j], radius)
        if progress:
            progress((i + 1) / n)
    return D


# ----------------------------- fitur ringkas (untuk SVM) -----------------------------
def rhythm_feats(sig):
    env = np.abs(hilbert(sig))
    w = int(0.04 * SR)
    env = np.convolve(env, np.ones(w) / w, mode="same")
    env = env / (env.max() + 1e-9)
    pk, _ = find_peaks(env, distance=int(0.12 * SR), prominence=0.15)
    dur = len(sig) / SR
    if len(pk) >= 3:
        ibi = np.diff(pk) / SR
        f = [len(pk) / dur, ibi.mean(), np.median(ibi), ibi.std(),
             ibi.std() / (ibi.mean() + 1e-9), ibi.max() / (ibi.min() + 1e-9)]
    else:
        f = [len(pk) / dur, 0, 0, 0, 0, 0]
    return f + [env.mean(), env.std(), float((env > 0.5).mean())]


def spectral_feats(sig):
    cen = librosa.feature.spectral_centroid(y=sig, sr=SR, n_fft=N_FFT, hop_length=HOP)[0]
    bw = librosa.feature.spectral_bandwidth(y=sig, sr=SR, n_fft=N_FFT, hop_length=HOP)[0]
    ro = librosa.feature.spectral_rolloff(y=sig, sr=SR, n_fft=N_FFT, hop_length=HOP)[0]
    fl = librosa.feature.spectral_flatness(y=sig, n_fft=N_FFT, hop_length=HOP)[0]
    zc = librosa.feature.zero_crossing_rate(sig, frame_length=N_FFT, hop_length=HOP)[0]
    return [cen.mean(), cen.std(), bw.mean(), ro.mean(), fl.mean(), zc.mean()]


def summary_vector(sig, raw_mfcc):
    """MFCC mean+std (26) + ritme (9) + spektral (6) = 41 fitur, sama dengan 'Semua fitur digabung'."""
    v = np.r_[raw_mfcc.mean(0), raw_mfcc.std(0), rhythm_feats(sig), spectral_feats(sig)]
    return np.nan_to_num(v)
