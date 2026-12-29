#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 29 17:33:55 2026

@author: neurosign
"""

"""Core logic for summarising MEG FIF files to a table.

One row per file. A file that cannot be read gets its message in 'error' and
the other files are still processed. Subject identity fields (name, id,
birthday) are not written.
"""

import csv
import datetime as dt
import os

import numpy as np
import mne
from mne.io.constants import FIFF

mne.set_log_level("error")

COLUMNS = [
    "file",
    "size_mb",
    "n_split_files",
    # recording
    "system",
    "system_source",
    "description",
    "project_name",
    "experimenter",
    "meas_date",
    "duration_s",
    "sfreq",
    "highpass",
    "lowpass",
    "line_freq",
    "gantry_angle_deg",
    "posture",
    # channels
    "n_channels",
    "n_mag",
    "n_grad",
    "n_eeg",
    "n_ecg",
    "n_eog",
    "n_emg",
    "n_stim",
    "n_misc",
    "n_chpi",
    "n_other",
    "n_bads",
    "bads",
    # digitisation
    "n_dig",
    "n_dig_cardinal",
    "n_dig_hpi",
    "n_dig_eeg",
    "n_dig_extra",
    "dig_coverage",
    "dig_uniformity",
    "dig_nn_median_mm",
    "dig_nn_max_gap_mm",
    "dig_sphere_radius_mm",
    "dig_sphere_resid_mm",
    "dig_below_nasion",
    # head position
    "has_dev_head_t",
    "head_centre_x_mm",
    "head_centre_y_mm",
    "head_centre_z_mm",
    "head_centre_dist_mm",
    "n_hpi_coils",
    "hpi_gof_min",
    "hpi_gof_mean",
    "hpi_accept",
    "chpi_freqs",
    # MaxFilter / processing
    "maxshield",
    "maxfilter_applied",
    "maxfilter_rank",
    "maxfilter_date",
    "maxfilter_experimenter",
    "maxfilter_creator",
    "sss_in_order",
    "sss_out_order",
    "sss_origin_mm",
    "sss_frame",
    "tsss",
    "tsss_buffer_s",
    "tsss_corr",
    "fine_calibration",
    "crosstalk",
    "n_maxfilter_runs",
    "n_projs",
    "n_projs_active",
    # optional signal scan
    "scan_s",
    "n_flat",
    "n_noisy",
    "noisy_channels",
    "mag_sd_fT",
    "grad_sd_fT_cm",
    "line_ratio_mag",
    "line_ratio_grad",
    "error",
]


# --------------------------------------------------------------------------
def _system(info):
    """VectorView or TRIUX. Returns (name, how it was decided)."""
    desc = (info.get("description") or "").lower()
    for key, name in (
        ("triux", "TRIUX"),
        ("vectorview", "VectorView"),
        ("vector view", "VectorView"),
    ):
        if key in desc:
            return name, "description"
    meg = [c["ch_name"] for c in info["chs"] if c["kind"] == FIFF.FIFFV_MEG_CH]
    coils = {int(c["coil_type"]) for c in info["chs"] if c["kind"] == FIFF.FIFFV_MEG_CH}
    if not meg:
        return "no MEG channels", "channels"
    if not coils & {3012, 3013, 3014, 3022, 3023, 3024}:
        return "not MEGIN 306", "coil types"
    # Neither the coil types nor the channel naming separate the two systems
    # reliably, so no guess is made when the description does not say.
    return "MEGIN 306 (model not stated)", "description has no model name"


def _date(x):
    if x is None:
        return ""
    if isinstance(x, dt.datetime):
        return x.isoformat(sep=" ", timespec="seconds")
    try:
        sec = int(np.atleast_1d(x)[0])
        if sec <= 0:
            return ""
        return dt.datetime.fromtimestamp(sec, dt.timezone.utc).isoformat(
            sep=" ", timespec="seconds"
        )
    except Exception:
        return str(x)


def _fib_sphere(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z**2)
    phi = i * np.pi * (3 - np.sqrt(5))
    return np.c_[r * np.cos(phi), r * np.sin(phi), z]


def dig_metrics(info, n_cells=40, reach_mm=25.0):
    """Coverage and uniformity of the digitised points over the upper head.

    All digitised points in head coordinates are used. A sphere is fitted and
    the part of it above the fiducial plane (z > 0 in head coordinates) is
    divided into n_cells patches of equal area.

    dig_coverage   : share of the upper head that lies within reach_mm of a
                     digitised point (0 to 1). Low = large empty regions.
    dig_uniformity : how evenly the points are spread over the patches,
                     as normalised entropy (0 to 1). 1 = the same number in
                     every patch, low = points bunched in a few places.
    dig_nn_median_mm, dig_nn_max_gap_mm : median and largest distance from a
                     point to its nearest neighbour.
    These definitions are specific to this script, not a published standard.
    """
    out = {}
    dig = [d for d in (info.get("dig") or []) if d["coord_frame"] == FIFF.FIFFV_COORD_HEAD]
    kinds = np.array([int(d["kind"]) for d in dig]) if dig else np.array([])
    out["n_dig"] = len(dig)
    out["n_dig_cardinal"] = int(np.sum(kinds == FIFF.FIFFV_POINT_CARDINAL))
    out["n_dig_hpi"] = int(np.sum(kinds == FIFF.FIFFV_POINT_HPI))
    out["n_dig_eeg"] = int(np.sum(kinds == FIFF.FIFFV_POINT_EEG))
    out["n_dig_extra"] = int(np.sum(kinds == FIFF.FIFFV_POINT_EXTRA))
    if len(dig) < 10:
        return out, None
    P = np.array([d["r"] for d in dig], float)
    shape = P[kinds != FIFF.FIFFV_POINT_CARDINAL]
    # sphere fit (linear least squares) on points above the fiducial plane
    Q = shape[shape[:, 2] > 0] if np.sum(shape[:, 2] > 0) >= 8 else shape
    A = np.c_[2 * Q, np.ones(len(Q))]
    sol = np.linalg.lstsq(A, (Q**2).sum(1), rcond=None)[0]
    c = sol[:3]
    r = float(np.sqrt(max(sol[3] + c @ c, 1e-12)))
    if not (0.05 < r < 0.15):  # implausible fit
        c, r = np.array([0.0, 0.0, 0.04]), 0.09
    out["dig_sphere_radius_mm"] = round(r * 1e3, 1)
    out["dig_sphere_resid_mm"] = round(float(np.std(np.linalg.norm(Q - c, axis=1) - r)) * 1e3, 2)
    out["dig_below_nasion"] = int(np.sum(shape[:, 2] < 0))

    up = shape[shape[:, 2] > 0]
    if len(up) >= 3:
        u = (up - c) / np.linalg.norm(up - c, axis=1, keepdims=True)
        # equal-area patches of the sphere that lie above the fiducial plane
        g = _fib_sphere(4 * n_cells)
        g = g[(c[2] + r * g[:, 2]) > 0]
        cells = g[np.linspace(0, len(g) - 1, min(n_cells, len(g))).astype(int)]
        counts = np.bincount(np.argmax(u @ cells.T, axis=1), minlength=len(cells))
        p = counts[counts > 0] / counts.sum()
        out["dig_uniformity"] = round(float(-(p * np.log(p)).sum() / np.log(len(cells))), 3)
        ang = np.arccos(np.clip((g @ u.T).max(axis=1), -1, 1))
        out["dig_coverage"] = round(float(np.mean(ang * r <= reach_mm / 1e3)), 3)
        d = np.linalg.norm(up[:, None] - up[None], axis=2)
        np.fill_diagonal(d, np.inf)
        nn = d.min(1)
        out["dig_nn_median_mm"] = round(float(np.median(nn)) * 1e3, 1)
        out["dig_nn_max_gap_mm"] = round(float(nn.max()) * 1e3, 1)
    return out, c


def _maxfilter(info):
    out = {"maxfilter_applied": "no"}
    ph = info.get("proc_history") or []
    sss = [p for p in ph if (p.get("max_info") or {}).get("sss_info")]
    out["n_maxfilter_runs"] = len(sss)
    if not sss:
        return out
    p = sss[0]  # most recent first
    mi = p["max_info"]
    si = mi["sss_info"]
    out.update(
        maxfilter_applied="yes",
        maxfilter_rank=int(si["nfree"]) if "nfree" in si else "",
        maxfilter_date=_date(p.get("date")),
        maxfilter_experimenter=p.get("experimenter", "") or "",
        maxfilter_creator=(p.get("creator", "") or "").strip().split("\n")[0],
        sss_in_order=si.get("in_order", ""),
        sss_out_order=si.get("out_order", ""),
        sss_frame={FIFF.FIFFV_COORD_HEAD: "head", FIFF.FIFFV_COORD_DEVICE: "device"}.get(
            int(si.get("frame", -1)), str(si.get("frame", ""))
        ),
    )
    if si.get("origin") is not None:
        out["sss_origin_mm"] = " ".join(f"{v*1e3:.1f}" for v in np.ravel(si["origin"]))
    st = mi.get("max_st") or {}
    out["tsss"] = "yes" if st else "no"
    if st:
        out["tsss_buffer_s"] = st.get("buflen", "")
        out["tsss_corr"] = st.get("subspcorr", "")
    out["fine_calibration"] = "yes" if mi.get("sss_cal") else "no"
    out["crosstalk"] = "yes" if mi.get("sss_ctc") else "no"
    return out


def _scan(raw, info, seconds):
    """Signal checks on a stretch from the middle of the recording."""
    out = {}
    sf = info["sfreq"]
    n = int(min(raw.n_times, seconds * sf))
    start = (raw.n_times - n) // 2
    picks = mne.pick_types(info, meg=True, exclude=[])
    if len(picks) == 0 or n < sf:
        return out
    x = raw.get_data(picks=picks, start=start, stop=start + n)
    x = x - x.mean(1, keepdims=True)
    types = np.array(raw.get_channel_types(picks=picks))
    names = np.array(info["ch_names"])[picks]
    out["scan_s"] = round(n / sf, 1)
    hp = max(1.0, info["highpass"] or 0)
    lp = min(40.0, 0.45 * sf)
    xf = mne.filter.filter_data(x, sf, hp, lp) if n > 3 * sf else x
    sd = xf.std(1)
    flat, noisy = [], []
    for t, key, scale in (("mag", "mag_sd_fT", 1e15), ("grad", "grad_sd_fT_cm", 1e13)):
        m = types == t
        if not m.any():
            continue
        med = np.median(sd[m])
        mad = 1.4826 * np.median(np.abs(sd[m] - med)) + 1e-30
        out[key] = round(float(med * scale), 2)
        flat += list(names[m][sd[m] < 0.05 * med])
        noisy += list(names[m][(sd[m] - med) / mad > 6])
    out["n_flat"] = len(flat)
    out["n_noisy"] = len(noisy)
    out["noisy_channels"] = " ".join(noisy + [f"{f}(flat)" for f in flat])
    lf = info.get("line_freq") or 50.0
    if lf < 0.45 * sf and n > 4 * sf:
        psd, fr = mne.time_frequency.psd_array_welch(
            x, sf, fmin=lf - 6, fmax=lf + 6, n_fft=int(2 * sf)
        )
        on = psd[:, np.abs(fr - lf) <= 0.6].max(1)
        off = np.median(psd[:, np.abs(fr - lf) >= 2.5], axis=1)
        for t, key in (("mag", "line_ratio_mag"), ("grad", "line_ratio_grad")):
            m = (types == t) & (off > 0)  # leave out channels with no signal
            if m.any():
                out[key] = round(float(np.median(on[m] / off[m])), 1)
    return out


def fif_info(path, scan_data=False, scan_seconds=60.0):
    """All fields for one file, as a dict."""
    row = dict.fromkeys(COLUMNS, "")
    row["file"] = str(path)
    raw = mne.io.read_raw_fif(path, allow_maxshield=True, preload=False, on_split_missing="ignore")
    info = raw.info
    row["size_mb"] = round(
        sum(os.path.getsize(f) for f in raw.filenames if f and os.path.exists(f)) / 1e6, 1
    )
    row["n_split_files"] = len(raw.filenames)

    row["system"], row["system_source"] = _system(info)
    row["description"] = info.get("description") or ""
    row["project_name"] = info.get("proj_name") or ""
    row["experimenter"] = info.get("experimenter") or ""
    row["meas_date"] = _date(info.get("meas_date"))
    row["duration_s"] = round(raw.n_times / info["sfreq"], 1)
    row["sfreq"] = round(float(info["sfreq"]), 3)
    row["highpass"] = round(float(info["highpass"]), 3)
    row["lowpass"] = round(float(info["lowpass"]), 3)
    row["line_freq"] = info.get("line_freq") or ""
    ga = info.get("gantry_angle")
    if ga is not None:
        row["gantry_angle_deg"] = ga
        row["posture"] = "supine" if ga < 30 else "upright"

    types = raw.get_channel_types()
    cnt = {t: types.count(t) for t in set(types)}
    row["n_channels"] = info["nchan"]
    for t in ("mag", "grad", "eeg", "ecg", "eog", "emg", "stim", "misc", "chpi"):
        row[f"n_{t}"] = cnt.pop(t, 0)
    row["n_other"] = sum(cnt.values())
    row["n_bads"] = len(info["bads"])
    row["bads"] = " ".join(info["bads"])

    dm, centre = dig_metrics(info)
    row.update(dm)

    t = info.get("dev_head_t")
    row["has_dev_head_t"] = "yes" if t is not None else "no"
    if t is not None and centre is not None:
        # head (sphere) centre seen from the helmet: device coordinates
        cd = mne.transforms.apply_trans(np.linalg.inv(t["trans"]), centre)
        for k, v in zip("xyz", cd):
            row[f"head_centre_{k}_mm"] = round(float(v) * 1e3, 1)
        row["head_centre_dist_mm"] = round(float(np.linalg.norm(cd)) * 1e3, 1)

    hm = info.get("hpi_meas") or []
    if hm and hm[-1].get("hpi_coils") is not None:
        row["n_hpi_coils"] = len(hm[-1]["hpi_coils"])
    hr = info.get("hpi_results") or []
    if hr and hr[-1].get("goodness") is not None:
        g = np.asarray(hr[-1]["goodness"], float)
        row["hpi_gof_min"] = round(float(g.min()), 4)
        row["hpi_gof_mean"] = round(float(g.mean()), 4)
        row["hpi_accept"] = hr[-1].get("accept", "")
    try:
        fr = mne.chpi.get_chpi_info(info, on_missing="ignore")[0]
        row["chpi_freqs"] = " ".join(f"{f:g}" for f in fr)
    except Exception:
        pass

    row["maxshield"] = "yes" if info.get("maxshield") else "no"
    row.update(_maxfilter(info))
    row["n_projs"] = len(info["projs"])
    row["n_projs_active"] = sum(bool(p["active"]) for p in info["projs"])

    if scan_data:
        row.update(_scan(raw, info, scan_seconds))
    return row


def fif_info_table(files, out_csv=None, scan_data=False, scan_seconds=60.0, verbose=True):
    """Rows for all files; writes a CSV when out_csv is given."""
    rows = []
    for f in files:
        try:
            row = fif_info(f, scan_data=scan_data, scan_seconds=scan_seconds)
        except Exception as e:
            row = dict.fromkeys(COLUMNS, "")
            row.update(file=str(f), error=f"{type(e).__name__}: {e}")
        rows.append(row)
        if verbose:
            if row["error"]:
                print(f"{os.path.basename(str(f)):40s} FAILED {row['error']}")
            else:
                print(
                    f"{os.path.basename(str(f)):40s} {row['system'][:10]:10s} "
                    f"{row['n_channels']} ch  {row['sfreq']:g} Hz  "
                    f"{row['duration_s']} s  bads {row['n_bads']}  "
                    f"dig {row['n_dig']}  SSS {row['maxfilter_applied']}"
                    + (
                        f" (rank {row['maxfilter_rank']})"
                        if row["maxfilter_applied"] == "yes"
                        else ""
                    )
                )
    if out_csv:
        with open(out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        if verbose:
            print(f"wrote {out_csv} ({len(rows)} rows, {len(COLUMNS)} columns)")
    return rows
