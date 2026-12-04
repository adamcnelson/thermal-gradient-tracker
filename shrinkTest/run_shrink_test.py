"""Dorsal-mask shrink test (partial-volume edge effects).

Runs the production Stage 7 pipeline (scripts/stage7_real_run.process_session) unchanged,
but intercepts the one dorsal_surface_temperature() call per sample to ALSO measure the
warped (thermal-space) dorsal mask shrunk to its innermost KEEP_FRACS of area, ranked by
distance from the mask edge. Every variant therefore sees the exact same frame, sync,
registration and mask -- only the edge trim differs.

Per lane writes shrinkTest/samples/<lane>_shrink_samples.csv (one row per measured sample).
Production outputs are written to a throwaway dir inside shrinkTest/, never landmark_outputs.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from scripts import stage7_real_run as s7  # noqa: E402

KEEP_FRACS = [0.9, 0.8, 0.7, 0.5]
RING_INNER_PX, RING_OUTER_PX = 2, 6  # local floor ring just outside the warped mask
MIN_PX = 10  # same floor as dorsal_surface_temperature(min_valid_pixels)
CONFIG = REPO / "thermalFeatures/retrack_v3_2026-10/stage7/stage7_sessions_config_retrack_v3_2026-10.json"
LANES = ["Test_3", "Test_3_Back", "Test_4", "Test_4_Back", "Test_7", "Test_7_Back"]

_current = {}
_records = []
_orig_measure = s7.measure_one_sample
_orig_dorsal_temp = s7.dorsal_surface_temperature


def edge_distance(mask):
    """Distance of each mask pixel to the nearest non-mask pixel (image border counts as edge)."""
    padded = np.pad(mask.astype(np.uint8), 1)
    return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]


def shrink_to_fraction(mask, dist, frac):
    """Keep the innermost `frac` of mask pixels by edge distance (ties broken by centroid distance)."""
    ys, xs = np.nonzero(mask)
    n_keep = max(MIN_PX, int(round(frac * len(ys))))
    if n_keep >= len(ys):
        return mask.copy()
    centroid_d = np.hypot(ys - ys.mean(), xs - xs.mean())
    order = np.lexsort((centroid_d, -dist[ys, xs]))[:n_keep]
    out = np.zeros_like(mask, dtype=bool)
    out[ys[order], xs[order]] = True
    return out


def ring_mask(mask, inner, outer):
    k = lambda r: np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    m = mask.astype(np.uint8)
    return cv2.dilate(m, k(outer)).astype(bool) & ~cv2.dilate(m, k(inner)).astype(bool)


def patched_dorsal_temp(thermal_celsius, warped_dorsal_mask, *a, **kw):
    meas = _orig_dorsal_temp(thermal_celsius, warped_dorsal_mask, *a, **kw)
    rec = dict(_current, n_px=int(warped_dorsal_mask.sum()),
               dorsal_orig=meas.mean_c, dorsal_orig_median=meas.median_c)
    if meas.valid:
        dist = edge_distance(warped_dorsal_mask)
        rec["max_edge_dist_px"] = float(dist[warped_dorsal_mask].max())
        for f in KEEP_FRACS:
            sm = shrink_to_fraction(warped_dorsal_mask, dist, f)
            rec[f"dorsal_keep{int(f * 100)}"] = float(thermal_celsius[sm].mean())
            rec[f"n_px_keep{int(f * 100)}"] = int(sm.sum())
        band = warped_dorsal_mask & ~shrink_to_fraction(warped_dorsal_mask, dist, 0.8)
        rec["edge_band20_mean"] = float(thermal_celsius[band].mean()) if band.any() else np.nan
        ring = ring_mask(warped_dorsal_mask, RING_INNER_PX, RING_OUTER_PX)
        rec["ring_floor_mean"] = float(thermal_celsius[ring].mean()) if ring.any() else np.nan
    _records.append(rec)
    return meas


def patched_measure(**kw):
    _current.clear()
    _current.update(thermal_t=kw["thermal_t"], stationary=kw["stationary"], bout_index=kw["bout_index"])
    rec, row = _orig_measure(**kw)
    if _records and _records[-1].get("thermal_t") == kw["thermal_t"]:
        _records[-1].update(posture=rec.get("posture"),
                            registration_low_confidence=rec.get("registration_low_confidence"),
                            local_edge_refined=rec.get("local_edge_refined"))
    return rec, row


s7.measure_one_sample = patched_measure
s7.dorsal_surface_temperature = patched_dorsal_temp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", nargs="+", default=LANES)
    args = ap.parse_args()
    out = REPO / "shrinkTest"
    (out / "samples").mkdir(parents=True, exist_ok=True)
    sessions = s7.load_sessions(str(CONFIG), REPO, s7.DEFAULT_THERMAL_SEQ_ROOT, s7.DEFAULT_RGB_VIDEO_ROOT)
    for lane in args.lanes:
        _records.clear()
        cfg = sessions[lane]
        s7.process_session(lane, cfg, str(out / "_stage7_scratch"))
        df = pd.DataFrame(_records)
        tr = pd.read_csv(cfg["tracking_csv"])[["elapsed_time_sec", "floor_temp_mean", "mouse_surface_temp_mean"]]
        df = pd.merge_asof(df.sort_values("thermal_t"), tr.sort_values("elapsed_time_sec"),
                           left_on="thermal_t", right_on="elapsed_time_sec", direction="nearest", tolerance=1.0)
        df.insert(0, "lane", lane)
        df.to_csv(out / "samples" / f"{lane}_shrink_samples.csv", index=False)
        print(f"[shrink] {lane}: {len(df)} samples written", flush=True)
    json.dump(dict(keep_fracs=KEEP_FRACS, ring_px=[RING_INNER_PX, RING_OUTER_PX], config=str(CONFIG)),
              open(out / "samples" / "run_params.json", "w"), indent=2)


if __name__ == "__main__":
    main()
