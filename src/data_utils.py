from pathlib import Path
import numpy as np
import pandas as pd
import wfdb
from scipy import signal

FS = 100
MINUTE_SAMPLES = FS * 60


def record_ids(data_dir):
    data_dir = Path(data_dir)
    return sorted({p.name[:-4] for p in data_dir.glob("*.hea") if p.name.endswith(".hea") and not p.name.endswith("er.hea") and not p.name.endswith("r.hea")})


def split_subjects(ids, seed=42):
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(ids), dtype=str)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(round(n * 0.60))
    n_val = int(round(n * 0.20))
    train = set(ids[:n_train].tolist())
    val = set(ids[n_train:n_train+n_val].tolist())
    test = set(ids[n_train+n_val:].tolist())
    return train, val, test


def read_record(data_dir, record_id):
    rec = wfdb.rdrecord(str(Path(data_dir) / record_id), channels=[0])
    ecg = np.asarray(rec.p_signal[:, 0], dtype=np.float32)
    ann = wfdb.rdann(str(Path(data_dir) / record_id), "apn")
    labels = np.asarray([1 if s == "A" else 0 for s in ann.symbol], dtype=np.int8)
    n_minutes = min(len(ecg) // MINUTE_SAMPLES, len(labels))
    ecg = ecg[:n_minutes * MINUTE_SAMPLES]
    return ecg, labels[:n_minutes], record_id


def robust_clean(window):
    x = np.asarray(window, dtype=np.float32)
    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros_like(x)
    median = np.nanmedian(x)
    x = np.where(finite, x, median)
    mad = np.nanmedian(np.abs(x - median))
    if mad > 1e-8:
        x = (x - median) / (1.4826 * mad)
    else:
        center = float(np.mean(x))
        std = float(np.std(x))
        x = (x - center) / std if std > 1e-8 else x - center
    x = np.clip(x, -10, 10)
    return x


def minute_features(window):
    x = robust_clean(window)
    if len(x) < 8:
        return np.zeros(22, dtype=np.float32)
    dx = np.diff(x)
    fft = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), d=1 / FS)
    bands = []
    for lo, hi in [(0.5, 4), (4, 8), (8, 15), (15, 40)]:
        mask = (freqs >= lo) & (freqs < hi)
        bands.append(float(np.sum(fft[mask] ** 2) + 1e-12))
    total = sum(bands) + 1e-12
    bands = [np.log10(v / total) for v in bands]
    hist, _ = np.histogram(x, bins=np.linspace(-3, 3, 9), density=True)
    features = [
        np.mean(x), np.std(x), np.median(x), np.min(x), np.max(x),
        np.percentile(x, 25), np.percentile(x, 75),
        np.mean(np.abs(dx)), np.std(dx),
        np.mean(x ** 2), np.max(np.abs(x)),
    ] + bands + hist.tolist()
    return np.asarray(features, dtype=np.float32)


def downsample(window, target_fs=10):
    x = robust_clean(window)
    factor = FS // target_fs
    n = len(x) // factor * factor
    if n == 0:
        return np.zeros(target_fs * 60, dtype=np.float32)
    x = x[:n].reshape(-1, factor).mean(axis=1)
    return x.astype(np.float32)


def build_windows(data_dir, ids):
    detection = {"x": [], "y": [], "subject": [], "start": [], "end": []}
    prediction = {"x": [], "y": [], "subject": [], "start": [], "end": []}
    feature_detection = {"x": [], "y": [], "subject": [], "start": [], "end": []}
    feature_prediction = {"x": [], "y": [], "subject": [], "start": [], "end": []}

    for rid in sorted(ids):
        ecg, labels, rid = read_record(data_dir, rid)
        n = len(labels)
        minutes = ecg.reshape(n, MINUTE_SAMPLES)
        for i in range(n):
            window = minutes[i]
            dfeat = minute_features(window)
            detection["x"].append(downsample(window, 10))
            detection["y"].append(labels[i])
            detection["subject"].append(rid)
            detection["start"].append(i * 60.0)
            detection["end"].append((i + 1) * 60.0)
            feature_detection["x"].append(dfeat)
            feature_detection["y"].append(labels[i])
            feature_detection["subject"].append(rid)
            feature_detection["start"].append(i * 60.0)
            feature_detection["end"].append((i + 1) * 60.0)

            if i >= 4 and i + 1 < n:
                history = minutes[i - 4:i + 1].reshape(-1)
                px = downsample(history, 10)
                f = np.concatenate([minute_features(minutes[j]) for j in range(i - 4, i + 1)])
                onset = int(labels[i] == 0 and labels[i + 1] == 1)
                prediction["x"].append(px)
                prediction["y"].append(onset)
                prediction["subject"].append(rid)
                prediction["start"].append((i - 4) * 60.0)
                prediction["end"].append((i + 1) * 60.0)
                feature_prediction["x"].append(f)
                feature_prediction["y"].append(onset)
                feature_prediction["subject"].append(rid)
                feature_prediction["start"].append((i - 4) * 60.0)
                feature_prediction["end"].append((i + 1) * 60.0)

    def finalize(d):
        d["x"] = np.asarray(d["x"], dtype=np.float32)
        d["y"] = np.asarray(d["y"], dtype=np.int8)
        d["subject"] = np.asarray(d["subject"])
        d["start"] = np.asarray(d["start"], dtype=np.float32)
        d["end"] = np.asarray(d["end"], dtype=np.float32)
        return d
    return finalize(detection), finalize(prediction), finalize(feature_detection), finalize(feature_prediction)
