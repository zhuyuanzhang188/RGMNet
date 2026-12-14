"""Reference K-of-N alarm generation and metadata validation.
The supplied evaluator uses window centers and consecutive rows per file,
including across gaps. It assumes nonoverlapping test windows for FPR/h.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from .metrics import event_metrics, interictal_hours

def attach_prob_to_meta(meta_path: Path, prob: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    df = pd.read_csv(meta_path)
    if len(df) != len(prob):
        raise ValueError(f"meta/prob length mismatch: {meta_path}: {len(df)} vs {len(prob)}")

    df = df.copy()
    if "sample_index" in df.columns:
        idx = pd.to_numeric(df["sample_index"], errors="raise").to_numpy()
        if not np.array_equal(np.sort(idx), np.arange(len(df))):
            raise ValueError(f"{meta_path}: sample_index must be a permutation of H5 row indices")
        df = df.sort_values("sample_index").reset_index(drop=True)
    if not np.isfinite(prob).all():
        raise ValueError(f"{meta_path}: non-finite model probabilities")
    df["prob"] = prob.reshape(-1).astype(float)
    df["y_from_file"] = y.reshape(-1).astype(int)

    if "label_after_split" in df.columns:
        df["eval_y"] = df["label_after_split"].astype(int)
    elif "label" in df.columns:
        df["eval_y"] = df["label"].astype(int)
    else:
        df["eval_y"] = df["y_from_file"]

    required = {"file_name", "window_start_sec", "window_center_sec", "seizure_id", "seizure_onset_sec"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{meta_path}: missing event metadata columns {sorted(missing)}")
    if not np.array_equal(df["eval_y"].to_numpy(), df["y_from_file"].to_numpy()):
        raise ValueError(f"{meta_path}: metadata labels do not match H5 order/labels")
    if not np.isfinite(df[["window_start_sec", "window_center_sec"]].to_numpy(dtype=float)).all():
        raise ValueError(f"{meta_path}: invalid window timestamps")
    return df


def generate_alarms_kofn(df: pd.DataFrame, threshold: float, k: int, n: int, refractory_sec: float) -> pd.DataFrame:
    df = df.copy()
    df["binary_pred"] = (df["prob"].astype(float) >= float(threshold)).astype(int)

    alarms = []

    for file_name, g in df.sort_values(["file_name", "window_start_sec"]).groupby("file_name", sort=False):
        g = g.reset_index(drop=True)
        pred = g["binary_pred"].to_numpy(dtype=np.int32)
        last_alarm_t = -1e18

        for i in range(len(g)):
            t = float(g.loc[i, "window_center_sec"])

            if t < last_alarm_t + refractory_sec:
                continue

            if i + 1 < n:
                continue

            recent_pos = int(pred[i - n + 1:i + 1].sum())

            if recent_pos >= k:
                row = g.loc[i]
                alarms.append({
                    "file_name": file_name,
                    "alarm_time_sec": t,
                    "alarm_window_start_sec": float(row["window_start_sec"]),
                    "prob_at_alarm": float(row["prob"]),
                    "threshold": float(threshold),
                    "alarm_k": int(k),
                    "alarm_n": int(n),
                    "recent_positive_count": recent_pos,
                })
                last_alarm_t = t

    return pd.DataFrame(alarms, columns=["file_name", "alarm_time_sec", "alarm_window_start_sec",
        "prob_at_alarm", "threshold", "alarm_k", "alarm_n", "recent_positive_count"])


def eval_alarm(df: pd.DataFrame, threshold: float, k: int, n: int, refractory_min: float, sop_min: float, sph_min: float, numts_sec: float):
    alarms = generate_alarms_kofn(
        df,
        threshold=threshold,
        k=k,
        n=n,
        refractory_sec=float(refractory_min) * 60.0,
    )
    m = event_metrics(
        df,
        alarms,
        sop_sec=float(sop_min) * 60.0,
        sph_sec=float(sph_min) * 60.0,
        numts_sec=float(numts_sec),
    )
    return m, alarms


def audit_event_meta(df, numts_sec, log, split):
    # The reference assumes non-overlapping test windows for its FPR/h denominator,
    # and counts consecutive rows within a file even across timestamp gaps.
    ordered = df.sort_values(["file_name", "window_start_sec"])
    dt = ordered.groupby("file_name")["window_start_sec"].diff().dropna().to_numpy(float)
    overlaps = int(np.sum(dt < numts_sec - 1e-3))
    gaps = int(np.sum(dt > numts_sec + 1e-3))
    if overlaps or gaps:
        log(f"[ALARM][WARN] {split}: {overlaps} overlapping/duplicate steps, {gaps} gaps; reference voting and hours retained.")
    offsets = df["window_center_sec"].to_numpy(float) - df["window_start_sec"].to_numpy(float)
    if len(offsets) and not np.allclose(offsets, numts_sec / 2, atol=0.1, rtol=0):
        log(f"[ALARM][WARN] {split}: window center/start offsets differ from numts_sec/2; verify metadata and window length.")
    if interictal_hours(df, numts_sec) <= 0:
        log(f"[ALARM][WARN] {split}: no interictal duration; FPR/h is not interpretable.")
    return {"overlap_steps": overlaps, "gap_steps": gaps}
