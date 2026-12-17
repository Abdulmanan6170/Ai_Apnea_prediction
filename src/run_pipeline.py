import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import wfdb

from data_utils import record_ids, split_subjects, build_windows, read_record, MINUTE_SAMPLES, FS
from train_models import train_baseline, train_deep
from evaluate import choose_threshold, metrics


def subset(d, subjects):
    mask = np.isin(d["subject"], list(subjects))
    return {k: v[mask] for k, v in d.items()}


def deep_seed_runs(task, train, val, test, seeds=(42, 43, 44), epochs=10):
    runs = []
    for seed in seeds:
        result = train_deep(train, val, test, seed=seed, epochs=epochs)
        threshold = choose_threshold(val["y"], result["val"])
        test_metrics = metrics(test["y"], result["test"], threshold)
        runs.append({"seed": seed, "threshold": threshold, "metrics": test_metrics,
                     "val_probability": result["val"], "test_probability": result["test"]})
    return runs


def summarize_deep(runs):
    names = ["AUPRC", "AUROC", "precision", "recall", "F1", "Brier"]
    out = {}
    for name in names:
        values = [r["metrics"][name] for r in runs]
        out[name] = (float(np.mean(values)), float(np.std(values)))
    return out


def build_horizon_windows(data_dir, ids, horizon_minutes):
    x, y, subject, start, end = [], [], [], [], []
    from data_utils import downsample, minute_features
    for rid in sorted(ids):
        ecg, labels, rid = read_record(data_dir, rid)
        n = len(labels)
        minutes = ecg.reshape(n, MINUTE_SAMPLES)
        for i in range(4, n - horizon_minutes):
            history = minutes[i - 4:i + 1].reshape(-1)
            x.append(downsample(history, 10))
            future = labels[i + 1:i + 1 + horizon_minutes]
            onset = int(labels[i] == 0 and np.any(future == 1))
            y.append(onset)
            subject.append(rid)
            start.append((i - 4) * 60.0)
            end.append((i + 1) * 60.0)
    return {"x": np.asarray(x, dtype=np.float32), "y": np.asarray(y, dtype=np.int8),
            "subject": np.asarray(subject), "start": np.asarray(start), "end": np.asarray(end)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    data_dir = Path(args.data).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ids = record_ids(data_dir)
    train_ids, val_ids, test_ids = split_subjects(ids, seed=42)

    detection, prediction, fdetection, fprediction = build_windows(data_dir, set(ids))

    np.savez_compressed(out_dir / "detection_windows.npz", x=detection["x"], y=detection["y"], subject=detection["subject"], start=detection["start"], end=detection["end"])
    np.savez_compressed(out_dir / "prediction_windows.npz", x=prediction["x"], y=prediction["y"], subject=prediction["subject"], start=prediction["start"], end=prediction["end"])

    split_summary = {"subjects": len(ids), "train": sorted(train_ids), "validation": sorted(val_ids), "test": sorted(test_ids)}

    results = {}
    final_probs = {}

    for task_name, deep_d, feat_d in [("detection", detection, fdetection), ("prediction", prediction, fprediction)]:
        trd, vald, td = subset(deep_d, train_ids), subset(deep_d, val_ids), subset(deep_d, test_ids)
        trf, valf, tf = subset(feat_d, train_ids), subset(feat_d, val_ids), subset(feat_d, test_ids)

        baseline = train_baseline(trf, valf, tf)
        base_threshold = choose_threshold(valf["y"], baseline["val"])
        base_test = metrics(tf["y"], baseline["test"], base_threshold)

        deep_runs = deep_seed_runs(task_name, trd, vald, td, epochs=args.epochs)
        chosen = next(r for r in deep_runs if r["seed"] == 42)

        results[task_name] = {
            "baseline": base_test,
            "baseline_prevalence_val": float(np.mean(valf["y"])),
            "deep_runs": summarize_deep(deep_runs),
            "deep_final_seed42": chosen["metrics"],
            "positive_prevalence_train": float(np.mean(trd["y"])),
            "positive_prevalence_val": float(np.mean(vald["y"])),
            "positive_prevalence_test": float(np.mean(td["y"])),
        }
        final_probs[task_name] = {"probability": chosen["test_probability"], "data": td,
                                  "threshold": chosen["threshold"]}

    # Shuffled-label control for prediction; if deep is properly specified, this should remove signal.
    trd, vald = subset(prediction, train_ids), subset(prediction, val_ids)
    trsh = {**trd, "y": trd["y"].copy()}
    rng = np.random.default_rng(123)
    rng.shuffle(trsh["y"])
    shuffled = train_deep(trsh, vald, subset(prediction, test_ids), seed=42, epochs=max(3, args.epochs // 2))
    shuffled_threshold = choose_threshold(vald["y"], shuffled["val"])
    # Test labels remain real for a control: this measures whether shuffled training transfers to real test outcomes.
    shuffled_metrics = metrics(subset(prediction, test_ids)["y"], shuffled["test"], shuffled_threshold)

    # Horizon sweep using logistic baseline on 1, 3, and 5 minute onset horizons.
    horizon_results = {}
    for h in [1, 3, 5]:
        d = build_horizon_windows(data_dir, set(ids), h)
        tr, va, te = subset(d, train_ids), subset(d, val_ids), subset(d, test_ids)
        # Use the same ECG feature family, aggregated by one-minute blocks for a fair prospective control.
        trf = {k: tr[k].copy() for k in tr}
        valf = {k: va[k].copy() for k in va}
        tef = {k: te[k].copy() for k in te}
        # Train a logistic model on per-window resampled sequences summarized as fixed features.
        trfeat = np.column_stack([trf["x"][:, i:i+100].mean(axis=1) if trf["x"].shape[1] >= i+100 else trf["x"][:, i].mean() for i in range(0, trf["x"].shape[1], 300)])
        valfeat = np.column_stack([valf["x"][:, i:i+100].mean(axis=1) if valf["x"].shape[1] >= i+100 else valf["x"][:, i].mean() for i in range(0, valf["x"].shape[1], 300)])
        tefeat = np.column_stack([tef["x"][:, i:i+100].mean(axis=1) if tef["x"].shape[1] >= i+100 else tef["x"][:, i].mean() for i in range(0, tef["x"].shape[1], 300)])
        trb = {"x": trfeat, "y": tr["y"]}; vab = {"x": valfeat, "y": va["y"]}; teb = {"x": tefeat, "y": te["y"]}
        b = train_baseline(trb, vab, teb)
        th = choose_threshold(vab["y"], b["val"])
        horizon_results[f"{h}-minute"] = metrics(teb["y"], b["test"], th)

    results["controls"] = {"prediction_shuffled_training_labels": shuffled_metrics,
                           "horizon_sweep_test_baseline": horizon_results}

    # Record-level dataset quality summary.
    hours = 0.0
    flat_windows = 0
    noisy_windows = 0
    class_counts = {"detection": {"A": int(detection["y"].sum()), "N": int((1-detection["y"]).sum())},
                    "prediction": {"A": int(prediction["y"].sum()), "N": int((1-prediction["y"]).sum())}}
    for rid in ids:
        ecg, labels, rid = read_record(data_dir, rid)
        hours += len(ecg) / FS / 3600
        for i in range(len(ecg)//MINUTE_SAMPLES):
            w = ecg[i*MINUTE_SAMPLES:(i+1)*MINUTE_SAMPLES]
            if np.nanstd(w) < 1e-6:
                flat_windows += 1
            if not np.isfinite(w).all():
                noisy_windows += 1

    split_summary.update({"total_hours": round(hours, 2), "sampling_rate_hz": FS,
                          "flat_signal_windows": flat_windows, "nonfinite_windows": noisy_windows,
                          "class_counts_windows": class_counts})

    (out_dir / "results.json").write_text(json.dumps({"split": split_summary, "results": results}, indent=2), encoding="utf-8")

    rows = []
    for task_name in ["detection", "prediction"]:
        info = final_probs[task_name]
        d = info["data"]
        pred = (info["probability"] >= info["threshold"]).astype(int)
        for i in range(len(d["y"])):
            if task_name == "detection":
                horizon_start = d["start"][i]
                horizon_end = d["end"][i]
            else:
                horizon_start = d["end"][i]
                horizon_end = d["end"][i] + 60.0
            rows.append({"subject_id": d["subject"][i],
                         "window_start": d["start"][i],
                         "window_end": d["end"][i],
                         "horizon_start": horizon_start,
                         "horizon_end": horizon_end,
                         "task": task_name,
                         "probability": float(info["probability"][i]),
                         "prediction": int(pred[i])})
    pd.DataFrame(rows).to_csv(out_dir.parent / "predictions.csv", index=False)

    print(json.dumps({"split": split_summary, "results": results}, indent=2))


if __name__ == "__main__":
    main()
