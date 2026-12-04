"""Capture per-sample RGB + thermal geometry for the shadow investigation.

Re-runs production Stage 7 (unchanged) on the 6 Test_3/4/7 lanes, but fully measures
only selected moving samples: every large event (|residual| > 4 C in the shrink test)
plus a random set of normal ones (|residual| < 1 C). For each, saves an .npz with the
RGB crop, background, loose + strict masks, RGB-space dorsal mask, the final per-sample
homography and the thermal frame, so shadow detectors can be tried offline.
Unselected samples are skipped (returned as failures), never measured.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from scripts import stage7_real_run as s7  # noqa: E402

CONFIG = REPO / "thermalFeatures/retrack_v3_2026-10/stage7/stage7_sessions_config_retrack_v3_2026-10.json"
OUT = REPO / "shrinkTest/shadow/npz"
N_NORMAL_PER_LANE = 60

_cap = {}
_orig = dict(measure=s7.measure_one_sample, seg=s7.segment_mouse_rgb,
             warp=s7.warp_mask_to_thermal, dorsal=s7.dorsal_surface_temperature)


def seg(crop, bg_model, **kw):
    m = _orig["seg"](crop, bg_model, **kw)
    key = "strict" if kw.get("threshold_sigma") == s7.DORSAL_STRICT_SIGMA else "loose"
    _cap[f"mask_{key}"] = m
    _cap["crop"], _cap["bg"] = crop, bg_model.background
    return m


def warp(mask, H, shape):
    _cap["last_warp"] = (mask, H)
    return _orig["warp"](mask, H, shape)


def dorsal(thermal, warped, *a, **kw):
    mask, H = _cap["last_warp"]
    _cap.update(dorsal_rgb=mask, H=H, thermal=thermal, warped_dorsal=warped)
    return _orig["dorsal"](thermal, warped, *a, **kw)


def make_measure(lane, wanted):
    def measure(**kw):
        key = round(kw["thermal_t"], 2)
        if key not in wanted:
            return dict(fail="skipped (not selected)"), None
        _cap.clear()
        rec, row = _orig["measure"](**kw)
        if "H" in _cap:
            np.savez_compressed(
                OUT / f"{lane}_t{kw['thermal_t']:.1f}.npz",
                crop=_cap["crop"], bg=_cap["bg"], mask_loose=_cap["mask_loose"],
                mask_strict=_cap["mask_strict"] if _cap["mask_strict"] is not None else _cap["mask_loose"],
                dorsal_rgb=_cap["dorsal_rgb"], H=_cap["H"], thermal=_cap["thermal"].astype(np.float32),
                warped_dorsal=_cap["warped_dorsal"], thermal_t=kw["thermal_t"], cls=wanted[key],
                posture=str(rec.get("posture")), local_edge_refined=bool(rec.get("local_edge_refined")),
                registration_correction_px=np.nan if rec.get("registration_correction_px") is None
                else rec["registration_correction_px"])
        return rec, row
    return measure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--triage", required=True, help="CSV of moving samples with lane, thermal_t, res")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tri = pd.read_csv(args.triage)
    s7.segment_mouse_rgb, s7.warp_mask_to_thermal, s7.dorsal_surface_temperature = seg, warp, dorsal
    sessions = s7.load_sessions(str(CONFIG), REPO, s7.DEFAULT_THERMAL_SEQ_ROOT, s7.DEFAULT_RGB_VIDEO_ROOT)
    rng = np.random.default_rng(0)
    for lane, g in tri.groupby("lane"):
        big = g[g["res"].abs() > 4]
        normal = g[g["res"].abs() < 1]
        normal = normal.iloc[rng.choice(len(normal), min(N_NORMAL_PER_LANE, len(normal)), replace=False)]
        wanted = {round(t, 2): ("big_dip" if r < 0 else "big_spike") for t, r in zip(big.thermal_t, big.res)}
        wanted.update({round(t, 2): "normal" for t in normal.thermal_t})
        s7.measure_one_sample = make_measure(lane, wanted)
        s7.process_session(lane, sessions[lane], str(REPO / "shrinkTest/_stage7_scratch_shadow"))
        print(f"[capture] {lane}: {len(wanted)} selected", flush=True)


if __name__ == "__main__":
    main()
