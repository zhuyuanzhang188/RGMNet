"""CHB-MIT preprocessing utilities from the supplied Truong-style script.
Source attribution: N. D. Truong et al., Convolutional neural networks for seizure
prediction using intracranial and scalp electroencephalogram, Neural Networks 105
(2018), 104–111. The supplied implementation is described as adapted from their
preprocessing logic. Verify the upstream code license before redistribution.
This source uses log-magnitude clipping, not z-score normalization.
"""
from __future__ import annotations
import os
from typing import Dict, Generator, Iterable, List, Optional, Tuple
import h5py
import numpy as np
import pandas as pd

FS = 256

def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def log_line(msg: str, log_path: Optional[str]) -> None:
    line = str(msg).rstrip("\n")
    print(line, flush=True)
    if log_path:
        ensure_dir(os.path.dirname(log_path))
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def strcv(i: int) -> str:
    if i < 10:
        return "0" + str(i)
    elif i < 100:
        return str(i)
    return str(i)


def patient_tag_from_int(p: int) -> str:
    return "chb" + strcv(int(p))


def get_chs_for_patient_original(target: str) -> List[str]:
    target = str(target)

    if target in ["13", "16"]:
        # Original code: no P8-O2 here.
        chs = [
            u"FP1-F7", u"F7-T7", u"T7-P7", u"P7-O1",
            u"FP1-F3", u"F3-C3", u"C3-P3", u"P3-O1",
            u"FP2-F4", u"F4-C4", u"C4-P4", u"P4-O2",
            u"FP2-F8", u"F8-T8", u"T8-P8",
            u"FZ-CZ", u"CZ-PZ",
        ]
    elif target in ["4"]:
        chs = [
            u"FP1-F7", u"F7-T7", u"T7-P7", u"P7-O1",
            u"FP1-F3", u"F3-C3", u"C3-P3", u"P3-O1",
            u"FP2-F4", u"F4-C4", u"C4-P4", u"P4-O2",
            u"FP2-F8", u"F8-T8", u"P8-O2",
            u"FZ-CZ", u"CZ-PZ", u"P7-T7", u"T7-FT9", u"FT10-T8",
        ]
    else:
        chs = [
            u"FP1-F7", u"F7-T7", u"T7-P7", u"P7-O1",
            u"FP1-F3", u"F3-C3", u"C3-P3", u"P3-O1",
            u"FP2-F4", u"F4-C4", u"C4-P4", u"P4-O2",
            u"FP2-F8", u"F8-T8", u"T8-P8", u"P8-O2",
            u"FZ-CZ", u"CZ-PZ", u"P7-T7", u"T7-FT9",
            u"FT9-FT10", u"FT10-T8",
        ]

    return list(chs)


def _norm_ch(s: str) -> str:
    s = str(s).strip()
    s = s.replace("EEG ", "").replace("EEG-", "").replace("EEG_", "")
    s = s.replace("–", "-").replace("—", "-").replace("_", "-")
    s = s.replace(" ", "")
    s = s.upper()

    # Strip duplicate numeric suffix like T8-P8-0 only when it is a bipolar channel.
    if len(s) > 2 and s.rsplit("-", 1)[-1].isdigit():
        base = s.rsplit("-", 1)[0]
        if "-" in base:
            s = base
    return s


def pick_channels_original_names_but_robust(raw, desired: List[str], log_path: Optional[str]) -> Optional[np.ndarray]:
    """
    Original used raw.pick_channels(chs). Modern MNE/EDF channel names can include prefixes
    or duplicate suffixes, so this function keeps the same desired channel policy but matches
    channel names robustly.
    """
    ch_names = list(getattr(raw, "ch_names", []))
    base_to_actual: Dict[str, str] = {}

    for nm in ch_names:
        k = _norm_ch(nm)
        if k not in base_to_actual:
            base_to_actual[k] = nm

    picks = []
    missing = []

    for ch in desired:
        key = _norm_ch(ch)
        if key in base_to_actual:
            picks.append(base_to_actual[key])
        else:
            found = None
            for nm in ch_names:
                if _norm_ch(nm).startswith(key):
                    found = nm
                    break
            if found is not None:
                picks.append(found)
            else:
                missing.append(ch)

    if missing:
        log_line(f"[SKIP EDF] missing channels: {missing}", log_path)
        return None

    try:
        # Prefer modern MNE API. Shape -> (samples, channels), like original dataframe values.
        data = raw.copy().pick(picks).get_data().T
        return data
    except Exception as e:
        log_line(f"[SKIP EDF] channel pick/get_data failed: {type(e).__name__}: {e}", log_path)
        return None


def load_signals_CHBMIT_original_meta(
    data_dir: str,
    target: str,
    data_type: str,
    log_path: Optional[str],
) -> Generator[Tuple[np.ndarray, Dict[str, object]], None, None]:
    """
    Yields:
      data: np.ndarray, shape (samples, channels)
      seg_meta: dict describing the extracted continuous segment

    For ictal/preictal:
      data is the 30-min SOP segment ending 5 min before seizure onset.
      segment_start_sec can be negative when the preictal interval crosses into previous EDF,
      which is intentional and preserves the original time relationship:
        valid prediction interval = [onset - 35min, onset - 5min].
    """
    from mne.io import read_raw_edf

    target = str(int(target))
    strtrg = "chb" + strcv(int(target))
    patient_dir = os.path.join(data_dir, strtrg)

    onset = pd.read_csv(os.path.join(data_dir, "seizure_summary.csv"), header=0)
    osfilenames = list(onset["File_name"])
    szstart = list(onset["Seizure_start"])
    szstop = list(onset["Seizure_stop"])

    segment = pd.read_csv(os.path.join(data_dir, "segmentation.csv"), header=None)
    nsfilenames = list(segment[segment[1] == 0][0])

    nsdict = {"0": []}
    targets = [str(i) for i in range(1, 24)]
    for t in targets:
        nslist = [
            elem for elem in nsfilenames
            if elem.find("chb%s_" % t) != -1
            or elem.find("chb0%s_" % t) != -1
            or elem.find("chb%sa_" % t) != -1
            or elem.find("chb%sb_" % t) != -1
            or elem.find("chb%sc_" % t) != -1
        ]
        nsdict[t] = nslist

    special_interictal_path = os.path.join(data_dir, "special_interictal.csv")
    special_interictal = pd.read_csv(special_interictal_path, header=None)
    sifilenames = list(special_interictal[0])
    sistart = list(special_interictal[1])
    sistop = list(special_interictal[2])

    if not os.path.isdir(patient_dir):
        raise FileNotFoundError(f"Patient dir not found: {patient_dir}")

    text_files = [f for f in os.listdir(patient_dir) if f.endswith(".edf")]

    if data_type == "ictal":
        filenames = [filename for filename in text_files if filename in osfilenames]
        csv_count = sum(1 for fn in osfilenames if str(fn).startswith(strtrg))
        log_line(f"[{strtrg}] CSV seizure rows={csv_count}; ictal EDF files matched={len(filenames)} {filenames}", log_path)
    elif data_type == "interictal":
        filenames = [filename for filename in text_files if filename in nsdict[target]]
        log_line(f"[{strtrg}] interictal EDF files matched={len(filenames)}", log_path)
    else:
        raise ValueError(f"Unknown data_type={data_type}")

    chs = get_chs_for_patient_original(target)
    yielded = 0
    skipped = 0

    for filename in filenames:
        fpath = os.path.join(patient_dir, filename)

        try:
            rawEEG = read_raw_edf(fpath, verbose=0, preload=True)
        except Exception as e:
            skipped += 1
            log_line(f"[SKIP EDF] unreadable {filename}: {type(e).__name__}: {e}", log_path)
            continue

        tmp = pick_channels_original_names_but_robust(rawEEG, chs, log_path)
        if tmp is None:
            skipped += 1
            log_line(f"[SKIP EDF] {filename} due to channel mismatch", log_path)
            continue

        if data_type == "ictal":
            SOP = 30 * 60 * FS
            indices = [ind for ind, x in enumerate(osfilenames) if x == filename]

            if len(indices) > 0:
                log_line(f"[{strtrg}] {len(indices)} seizure(s) in file {filename}", log_path)

            prev_sp = -1e6

            for ii in range(len(indices)):
                seizure_row_index = int(indices[ii])
                onset_sec = float(szstart[seizure_row_index])
                stop_sec = float(szstop[seizure_row_index])

                st = int(onset_sec * FS - 5 * 60 * FS)  # SPH=5min, original
                sp = int(stop_sec * FS)

                # Original previous-file detection, including chb02 special filename.
                if filename[6] == "_":
                    seq = int(filename[7:9])
                else:
                    seq = int(filename[6:8])

                if filename == "chb02_16+.edf":
                    prevfile = "chb02_16.edf"
                else:
                    if filename[6] == "_":
                        prevfile = "%s_%s.edf" % (filename[:6], strcv(seq - 1))
                    else:
                        prevfile = "%s_%s.edf" % (filename[:5], strcv(seq - 1))

                # Original prev_sp condition.
                if st - SOP > prev_sp:
                    prev_sp = sp

                    data = None
                    if st - SOP >= 0:
                        data = tmp[st - SOP:st]
                    else:
                        prevpath = os.path.join(patient_dir, prevfile)

                        if os.path.exists(prevpath):
                            try:
                                raw_prev = read_raw_edf(prevpath, preload=True, verbose=0)
                                prevtmp = pick_channels_original_names_but_robust(raw_prev, chs, log_path)
                            except Exception as e:
                                prevtmp = None
                                log_line(f"[WARN] previous EDF read failed {prevfile}: {type(e).__name__}: {e}", log_path)

                            if prevtmp is not None:
                                if st > 0:
                                    data = np.concatenate((prevtmp[st - SOP:], tmp[:st]), axis=0)
                                else:
                                    data = prevtmp[st - SOP:st]
                            else:
                                if st > 0:
                                    data = tmp[:st]
                                else:
                                    log_line(f"[WARN] {filename} has no useful preictal data; st={st}", log_path)
                                    skipped += 1
                                    continue
                        else:
                            if st > 0:
                                data = tmp[:st]
                            else:
                                # Original printed warning and continued.
                                log_line(f"[WARN] file {filename} does not contain useful info; prevfile missing={prevfile}", log_path)
                                skipped += 1
                                continue
                else:
                    prev_sp = sp
                    log_line(
                        f"[SKIP seizure overlap] {filename} row={seizure_row_index} "
                        f"st-SOP={st-SOP} <= prev_sp; original prev_sp logic",
                        log_path,
                    )
                    skipped += 1
                    continue

                if data is None:
                    skipped += 1
                    continue

                log_line(f"[ictal segment] {filename} seizure_row={seizure_row_index} data shape={data.shape}", log_path)

                if data.shape[0] == SOP:
                    yielded += 1
                    seg_meta = {
                        "patient": strtrg,
                        "target": target,
                        "file_name": filename,
                        "segment_type": "preictal",
                        "seizure_id": seizure_row_index,
                        "seizure_onset_sec": onset_sec,
                        "seizure_stop_sec": stop_sec,
                        # Time axis relative to current seizure EDF, exactly matching onset_sec.
                        "segment_start_sec": float((st - SOP) / FS),
                        "segment_end_sec": float(st / FS),
                        "sop_sec": 30 * 60,
                        "sph_sec": 5 * 60,
                        "source_prevfile": prevfile if st - SOP < 0 else "",
                        "crosses_prev_edf": int(st - SOP < 0),
                    }
                    yield data, seg_meta
                else:
                    skipped += 1
                    log_line(
                        f"[SKIP length mismatch] {filename} seizure_row={seizure_row_index}: "
                        f"got={data.shape[0]} expected={SOP} prevfile={prevfile}",
                        log_path,
                    )
                    continue

        elif data_type == "interictal":
            if filename in sifilenames:
                idx = sifilenames.index(filename)
                stsec = int(sistart[idx])
                spsec = int(sistop[idx])
                if spsec < 0:
                    data = tmp[stsec * FS:]
                    segment_end_sec = stsec + data.shape[0] / FS
                else:
                    data = tmp[stsec * FS:spsec * FS]
                    segment_end_sec = float(spsec)
                segment_start_sec = float(stsec)
            else:
                data = tmp
                segment_start_sec = 0.0
                segment_end_sec = float(data.shape[0] / FS)

            yielded += 1
            log_line(f"[interictal segment] {filename} data shape={data.shape}", log_path)

            seg_meta = {
                "patient": strtrg,
                "target": target,
                "file_name": filename,
                "segment_type": "interictal",
                "seizure_id": -1,
                "seizure_onset_sec": -1.0,
                "seizure_stop_sec": -1.0,
                "segment_start_sec": segment_start_sec,
                "segment_end_sec": segment_end_sec,
                "sop_sec": 30 * 60,
                "sph_sec": 5 * 60,
                "source_prevfile": "",
                "crosses_prev_edf": 0,
            }
            yield data, seg_meta

    log_line(f"[{strtrg}] load {data_type}: yielded={yielded}, skipped_or_warnings={skipped}", log_path)


def load_sampling_overlap(data_root: str, target_int: int) -> float:
    path1 = os.path.join(data_root, "sampling_CHBMIT.csv")
    if not os.path.exists(path1):
        raise FileNotFoundError(path1)
    df_sampling = pd.read_csv(path1, header=0, index_col=None)
    row = df_sampling[df_sampling.Subject == int(target_int)]
    if row.empty:
        raise ValueError(f"sampling_CHBMIT.csv missing Subject={target_int}")
    return float(row.ictal_ovl.values[0])


def make_stft_feature(
    s: np.ndarray,
    data_type: str,
    dtype_out: str,
) -> np.ndarray:
    """
    Original CHBMIT STFT logic:
      stft.spectrogram(..., framelength=256, centered=False)
      transpose to (channels, time, freq)
      concatenate freq bins [1:57], [64:117], [124:]
      log10
      <=0 -> 0
      reshape to (1, C, T, F) per sample batch
    """
    import stft
    stft_data = stft.spectrogram(s, framelength=FS, centered=False)
    stft_data = np.transpose(stft_data, (2, 1, 0))
    stft_data = np.abs(stft_data) + 1e-6

    # CHBMIT original frequency-bin selection.
    stft_data = np.concatenate(
        (stft_data[:, :, 1:57], stft_data[:, :, 64:117], stft_data[:, :, 124:]),
        axis=-1,
    )

    stft_data = np.log10(stft_data)
    stft_data[stft_data <= 0] = 0

    out_dtype = np.float16 if dtype_out == "float16" else np.float32
    stft_data = stft_data.reshape(
        -1,
        1,
        stft_data.shape[0],
        stft_data.shape[1],
        stft_data.shape[2],
    )
    return stft_data.astype(out_dtype, copy=False)


def preprocess_segments_to_features_original_meta(
    segments: Iterable[Tuple[np.ndarray, Dict[str, object]]],
    target_int: int,
    data_root: str,
    data_type: str,
    numts: int = 5,
    dtype_out: str = "float16",
    scale_uv: bool = True,
    log_path: Optional[str] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[pd.DataFrame]]:
    """
    Returns list per original segment:
      X_list: each element shape (n_windows,1,C,9,114)
      y_list: each element shape (n_windows,)
      meta_list: each element length n_windows
    """
    assert data_type in ("ictal", "interictal")
    ictal = (data_type == "ictal")
    interictal = (data_type == "interictal")

    targetFrequency = FS
    window_len = int(targetFrequency * numts)

    ictal_ovl_pt = load_sampling_overlap(data_root, target_int)
    ictal_ovl_len = int(targetFrequency * ictal_ovl_pt * numts)

    X: List[np.ndarray] = []
    y: List[np.ndarray] = []
    metas: List[pd.DataFrame] = []

    n_segments = 0
    for data, seg_meta in segments:
        n_segments += 1

        if scale_uv:
            # Modern MNE commonly returns Volts. Original code effectively assumed µV-scale values.
            data = data * 1e6

        y_value = 1 if ictal else 0

        X_temp: List[np.ndarray] = []
        y_temp: List[int] = []
        meta_rows: List[Dict[str, object]] = []

        totalSample = int(data.shape[0] / targetFrequency / numts) + 1
        segment_start_sec = float(seg_meta.get("segment_start_sec", 0.0))

        # Non-overlapping windows, original loop.
        for i in range(totalSample):
            start_sample = i * window_len
            end_sample = (i + 1) * window_len

            if end_sample <= data.shape[0]:
                s = data[start_sample:end_sample, :]
                feat = make_stft_feature(s, data_type=data_type, dtype_out=dtype_out)

                win_start_sec = segment_start_sec + start_sample / FS
                win_end_sec = segment_start_sec + end_sample / FS
                win_center_sec = (win_start_sec + win_end_sec) / 2.0

                X_temp.append(feat)
                y_temp.append(y_value)
                meta_rows.append({
                    **seg_meta,
                    "label": int(y_value),
                    "is_overlap": 0,
                    "is_preictal_zone": int(ictal),
                    "is_interictal": int(interictal),
                    "window_index_in_segment": int(i),
                    "window_start_sec": float(win_start_sec),
                    "window_end_sec": float(win_end_sec),
                    "window_center_sec": float(win_center_sec),
                    "numts_sec": int(numts),
                    "fs": int(FS),
                })

        # Original ictal overlapping augmentation.
        if ictal and ictal_ovl_len > 0:
            i = 1
            log_line(f"[{seg_meta.get('patient')}] ictal_ovl_len={ictal_ovl_len}", log_path)

            while (window_len + (i + 1) * ictal_ovl_len <= data.shape[0]):
                start_sample = i * ictal_ovl_len
                end_sample = start_sample + window_len
                s = data[start_sample:end_sample, :]

                feat = make_stft_feature(s, data_type=data_type, dtype_out=dtype_out)

                win_start_sec = segment_start_sec + start_sample / FS
                win_end_sec = segment_start_sec + end_sample / FS
                win_center_sec = (win_start_sec + win_end_sec) / 2.0

                X_temp.append(feat)
                y_temp.append(2)
                meta_rows.append({
                    **seg_meta,
                    "label": 2,
                    "is_overlap": 1,
                    "is_preictal_zone": 1,
                    "is_interictal": 0,
                    "window_index_in_segment": int(i),
                    "window_start_sec": float(win_start_sec),
                    "window_end_sec": float(win_end_sec),
                    "window_center_sec": float(win_center_sec),
                    "numts_sec": int(numts),
                    "fs": int(FS),
                })
                i += 1

        if not X_temp:
            log_line(f"[WARN] no windows generated for segment {seg_meta}", log_path)
            continue

        X_seg = np.concatenate(X_temp, axis=0)
        y_seg = np.asarray(y_temp, dtype=np.uint8)
        meta_df = pd.DataFrame(meta_rows)

        if X_seg.shape[0] != y_seg.shape[0] or X_seg.shape[0] != len(meta_df):
            raise RuntimeError("Internal mismatch among X/y/meta lengths.")

        X.append(X_seg)
        y.append(y_seg)
        metas.append(meta_df)

    log_line(
        f"[preprocess {data_type}] segments_in={n_segments}, groups_out={len(y)}, "
        f"scale_uv={scale_uv}, numts={numts}",
        log_path,
    )

    return X, y, metas


def _concat_meta(meta_list: List[pd.DataFrame]) -> pd.DataFrame:
    if len(meta_list) == 0:
        return pd.DataFrame()
    return pd.concat(meta_list, axis=0, ignore_index=True)


def train_val_loo_split_original_meta(
    ictal_X: List[np.ndarray],
    ictal_y: List[np.ndarray],
    ictal_meta: List[pd.DataFrame],
    interictal_X: List[np.ndarray],
    interictal_y: List[np.ndarray],
    interictal_meta: List[pd.DataFrame],
    val_ratio: float,
    log_path: Optional[str] = None,
):
    """
    Original train_val_loo_split, extended to carry meta in parallel.

    Important: preserves original quirks:
      - interictal_fold_len = int(round(...))
      - +1 offset in some interictal training slices
      - train/val: y==2 -> 1
      - test: remove y==2
      - val size trimmed to multiple of 4
    """
    nfold = len(ictal_y)
    if nfold < 2:
        raise ValueError(f"Need at least 2 seizures/groups for LOO, got nfold={nfold}")

    # Original code concatenates interictal if list.
    interictal_X_cat = np.concatenate(interictal_X, axis=0)
    interictal_y_cat = np.concatenate(interictal_y, axis=0)
    interictal_meta_cat = _concat_meta(interictal_meta)

    interictal_fold_len = int(round(1.0 * interictal_y_cat.shape[0] / nfold))
    log_line(f"[split] nfold={nfold}; interictal_fold_len={interictal_fold_len}", log_path)

    for i in range(nfold):
        X_test_ictal = ictal_X[i]
        y_test_ictal = ictal_y[i]
        m_test_ictal = ictal_meta[i].copy()

        X_test_interictal = interictal_X_cat[i * interictal_fold_len:(i + 1) * interictal_fold_len]
        y_test_interictal = interictal_y_cat[i * interictal_fold_len:(i + 1) * interictal_fold_len]
        m_test_interictal = interictal_meta_cat.iloc[i * interictal_fold_len:(i + 1) * interictal_fold_len].copy()

        if i == 0:
            X_train_ictal = np.concatenate(ictal_X[1:], axis=0)
            y_train_ictal = np.concatenate(ictal_y[1:], axis=0)
            m_train_ictal = _concat_meta(ictal_meta[1:])

            X_train_interictal = interictal_X_cat[(i + 1) * interictal_fold_len + 1:]
            y_train_interictal = interictal_y_cat[(i + 1) * interictal_fold_len + 1:]
            m_train_interictal = interictal_meta_cat.iloc[(i + 1) * interictal_fold_len + 1:].copy()

        elif i < nfold - 1:
            X_train_ictal = np.concatenate(ictal_X[:i] + ictal_X[i + 1:], axis=0)
            y_train_ictal = np.concatenate(ictal_y[:i] + ictal_y[i + 1:], axis=0)
            m_train_ictal = _concat_meta(ictal_meta[:i] + ictal_meta[i + 1:])

            X_train_interictal = np.concatenate(
                [interictal_X_cat[:i * interictal_fold_len],
                 interictal_X_cat[(i + 1) * interictal_fold_len + 1:]],
                axis=0,
            )
            y_train_interictal = np.concatenate(
                [interictal_y_cat[:i * interictal_fold_len],
                 interictal_y_cat[(i + 1) * interictal_fold_len + 1:]],
                axis=0,
            )
            m_train_interictal = pd.concat(
                [interictal_meta_cat.iloc[:i * interictal_fold_len],
                 interictal_meta_cat.iloc[(i + 1) * interictal_fold_len + 1:]],
                axis=0,
                ignore_index=True,
            )

        else:
            X_train_ictal = np.concatenate(ictal_X[:i], axis=0)
            y_train_ictal = np.concatenate(ictal_y[:i], axis=0)
            m_train_ictal = _concat_meta(ictal_meta[:i])

            X_train_interictal = interictal_X_cat[:i * interictal_fold_len]
            y_train_interictal = interictal_y_cat[:i * interictal_fold_len]
            m_train_interictal = interictal_meta_cat.iloc[:i * interictal_fold_len].copy()

        log_line(f"[fold {i:02d}] before balance ictal={y_train_ictal.shape}, interictal={y_train_interictal.shape}", log_path)

        # Original interictal downsampling.
        down_spl = int(np.floor(y_train_interictal.shape[0] / y_train_ictal.shape[0]))
        if down_spl > 1:
            X_train_interictal = X_train_interictal[::down_spl]
            y_train_interictal = y_train_interictal[::down_spl]
            m_train_interictal = m_train_interictal.iloc[::down_spl].copy()
        elif down_spl == 1:
            X_train_interictal = X_train_interictal[:X_train_ictal.shape[0]]
            y_train_interictal = y_train_interictal[:X_train_ictal.shape[0]]
            m_train_interictal = m_train_interictal.iloc[:X_train_ictal.shape[0]].copy()

        log_line(f"[fold {i:02d}] after balance ictal={y_train_ictal.shape}, interictal={y_train_interictal.shape}", log_path)

        # Original train/val split by tail ratio, per class.
        cut_i = int(X_train_ictal.shape[0] * (1 - val_ratio))
        cut_n = int(X_train_interictal.shape[0] * (1 - val_ratio))

        X_train = np.concatenate((X_train_ictal[:cut_i], X_train_interictal[:cut_n]), axis=0)
        y_train = np.concatenate((y_train_ictal[:cut_i], y_train_interictal[:cut_n]), axis=0)
        m_train = pd.concat(
            [m_train_ictal.iloc[:cut_i], m_train_interictal.iloc[:cut_n]],
            axis=0,
            ignore_index=True,
        )

        X_val = np.concatenate((X_train_ictal[cut_i:], X_train_interictal[cut_n:]), axis=0)
        y_val = np.concatenate((y_train_ictal[cut_i:], y_train_interictal[cut_n:]), axis=0)
        m_val = pd.concat(
            [m_train_ictal.iloc[cut_i:], m_train_interictal.iloc[cut_n:]],
            axis=0,
            ignore_index=True,
        )

        # Original: val trimmed to multiple of 4.
        nb_val = X_val.shape[0] - X_val.shape[0] % 4
        X_val = X_val[:nb_val]
        y_val = y_val[:nb_val]
        m_val = m_val.iloc[:nb_val].copy()

        # train/val: label 2 -> 1.
        y_train = y_train.copy()
        y_val = y_val.copy()
        y_train[y_train == 2] = 1
        y_val[y_val == 2] = 1

        m_train = m_train.copy()
        m_val = m_val.copy()
        m_train["label_after_split"] = y_train.astype(int)
        m_val["label_after_split"] = y_val.astype(int)

        # Test: concatenate ictal + interictal, then remove overlap label 2.
        X_test = np.concatenate((X_test_ictal, X_test_interictal), axis=0)
        y_test = np.concatenate((y_test_ictal, y_test_interictal), axis=0)
        m_test = pd.concat([m_test_ictal, m_test_interictal], axis=0, ignore_index=True)

        keep = (y_test != 2)
        X_test = X_test[keep]
        y_test = y_test[keep]
        m_test = m_test.loc[keep].reset_index(drop=True).copy()
        m_test["label_after_split"] = y_test.astype(int)

        for split_name, meta_df in [("train", m_train), ("val", m_val), ("test", m_test)]:
            meta_df["fold"] = int(i)
            meta_df["split"] = split_name
            meta_df["sample_index"] = np.arange(len(meta_df), dtype=int)

        log_line(
            f"[fold {i:02d}] X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}; "
            f"test ictal={X_test_ictal.shape}, test interictal={X_test_interictal.shape}",
            log_path,
        )

        yield X_train, y_train, m_train, X_val, y_val, m_val, X_test, y_test, m_test


def write_h5(path: str, X: np.ndarray, y: np.ndarray) -> Dict[str, object]:
    ensure_dir(os.path.dirname(path))

    # Use float32 for statistics to avoid float16 reduction overflow on large arrays.
    X32 = X.astype(np.float32, copy=False) if X.size else X
    stats = {
        "n": int(y.shape[0]),
        "n0": int((y == 0).sum()),
        "n1": int((y == 1).sum()),
        "n2": int((y == 2).sum()),
        "shape": list(X.shape),
        "dtype": str(X.dtype),
        "xmin": float(np.min(X32)) if X.size else 0.0,
        "xmax": float(np.max(X32)) if X.size else 0.0,
        "mean": float(np.mean(X32)) if X.size else 0.0,
        "std": float(np.std(X32)) if X.size else 0.0,
    }

    with h5py.File(path, "w") as f:
        chunks_x = (min(256, X.shape[0]),) + X.shape[1:]
        # lzf is much faster than gzip and still compresses moderately.
        f.create_dataset("X", data=X, compression="lzf", chunks=chunks_x)
        f.create_dataset(
            "y",
            data=y.astype(np.uint8),
            compression="lzf",
            chunks=(min(4096, y.shape[0]),),
        )

    return stats


def write_split(
    fold_dir: str,
    split: str,
    X: np.ndarray,
    y: np.ndarray,
    meta: pd.DataFrame,
) -> Dict[str, object]:
    if X.shape[0] != y.shape[0] or X.shape[0] != len(meta):
        raise RuntimeError(f"{split}: X/y/meta length mismatch: X={X.shape[0]}, y={y.shape[0]}, meta={len(meta)}")

    h5_stats = write_h5(os.path.join(fold_dir, f"{split}.h5"), X, y)

    meta_path = os.path.join(fold_dir, f"{split}_meta.csv")
    meta.to_csv(meta_path, index=False, encoding="utf-8")

    return {
        **h5_stats,
        "meta_rows": int(len(meta)),
        "meta_path": meta_path,
    }
