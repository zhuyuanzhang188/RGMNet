"""Window-level and event-level metrics from the supplied 15 s runner."""
from typing import Dict
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score

def compute_metrics_binary(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> Dict[str, float]:
    y_true = y_true.astype(np.int32)
    y_prob = y_prob.astype(np.float64)
    y_pred = (y_prob >= thr).astype(np.int32)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    sen = tp / (tp + fn + 1e-12)
    spe = tn / (tn + fp + 1e-12)
    fpr = fp / (fp + tn + 1e-12)
    acc = (tp + tn) / (tp + tn + fp + fn + 1e-12)

    auc = float("nan")
    try:
        if len(np.unique(y_true)) == 2:
            auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        pass

    f1 = float("nan")
    try:
        f1 = float(f1_score(y_true, y_pred))
    except Exception:
        pass

    return {
        "auc": auc, "sen": float(sen), "spe": float(spe), "f1": f1, "fpr": float(fpr),
        "acc": float(acc), "thr": float(thr),
        "tp": float(tp), "tn": float(tn), "fp": float(fp), "fn": float(fn),
    }


def get_seizure_table(df: pd.DataFrame, sop_sec: float, sph_sec: float) -> pd.DataFrame:
    if "is_preictal_zone" in df.columns:
        pos = df[df["is_preictal_zone"].astype(int) == 1].copy()
    else:
        pos = df[df["eval_y"].astype(int) == 1].copy()

    pos = pos[pos["seizure_id"].astype(float) >= 0]

    if pos.empty:
        return pd.DataFrame(columns=["file_name", "seizure_id", "seizure_onset_sec", "start", "end"])

    group_cols = ["file_name", "seizure_id", "seizure_onset_sec"]
    tab = pos.groupby(group_cols, dropna=False).agg(
        pred_window_start_sec=("window_start_sec", "min"),
        pred_window_end_sec=("window_center_sec", "max"),
    ).reset_index()

    tab["start"] = tab["seizure_onset_sec"].astype(float) - float(sph_sec) - float(sop_sec)
    tab["end"] = tab["seizure_onset_sec"].astype(float) - float(sph_sec)
    return tab


def interictal_hours(df: pd.DataFrame, numts_sec: float) -> float:
    if "is_interictal" in df.columns:
        n = int((df["is_interictal"].astype(int) == 1).sum())
    else:
        n = int((df["eval_y"].astype(int) == 0).sum())

    return float(n) * float(numts_sec) / 3600.0


def event_metrics(df: pd.DataFrame, alarms: pd.DataFrame, sop_sec: float, sph_sec: float, numts_sec: float) -> Dict[str, float]:
    seizures = get_seizure_table(df, sop_sec=sop_sec, sph_sec=sph_sec)
    predicted = set()
    warnings = []
    n_false = 0

    for _, ar in alarms.iterrows():
        alarm_t = float(ar["alarm_time_sec"])
        alarm_file = str(ar["file_name"])
        hit = False

        for _, sz in seizures.iterrows():
            if str(sz["file_name"]) != alarm_file:
                continue

            if float(sz["start"]) <= alarm_t <= float(sz["end"]):
                predicted.add(str(sz["seizure_id"]))
                warnings.append((float(sz["seizure_onset_sec"]) - alarm_t) / 60.0)
                hit = True
                break

        if not hit:
            n_false += 1

    hours = interictal_hours(df, numts_sec)
    n_total = int(len(seizures))

    return {
        "event_sen": float(len(predicted) / n_total) if n_total > 0 else float("nan"),
        "fpr_per_hour": float(n_false / max(hours, 1e-12)),
        "n_predicted_seizures": int(len(predicted)),
        "n_total_seizures": n_total,
        "n_false_alarms": int(n_false),
        "n_alarms": int(len(alarms)),
        "interictal_hours": float(hours),
        "mean_warning_time_min": float(np.mean(warnings)) if warnings else float("nan"),
        "median_warning_time_min": float(np.median(warnings)) if warnings else float("nan"),
    }
