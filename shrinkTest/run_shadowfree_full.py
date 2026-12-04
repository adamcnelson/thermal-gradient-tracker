"""Full-timeseries check of shadow-free registration.

For every sample on the lanes given, runs production Stage 7 unchanged and also re-measures
dorsal with analyze_shadow.analyze_one():
  t_prod        production
  t_excl_rereg  shadow-free core: registration redone on the shadow-free loose mask, then
                local_edge_refine, measured over the shadow-free dorsal core
  t_noedge      production masks, edge refine off
Shadow = RGB pixels with frame/background ratio >= CORE_RATIO.
Writes shrinkTest/shadow/full/<lane>_shadowfree_samples.csv.
Test_3 is excluded by default (local thermal crop doesn't match production's).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "shrinkTest"))
from scripts import stage7_real_run as s7  # noqa: E402
import analyze_shadow as ash  # noqa: E402

OUT = REPO / "shrinkTest/shadow/full"
_cap, _rows = {}, []
_orig = dict(measure=s7.measure_one_sample, seg=s7.segment_mouse_rgb,
             warp=s7.warp_mask_to_thermal, dorsal=s7.dorsal_surface_temperature)


def seg(crop, bg_model, **kw):
    m = _orig["seg"](crop, bg_model, **kw)
    _cap["mask_strict" if kw.get("threshold_sigma") == s7.DORSAL_STRICT_SIGMA else "mask_loose"] = m
    _cap["crop"], _cap["bg"] = crop, bg_model.background
    return m


def warp(mask, H, shape):
    _cap["last_warp"] = (mask, H)
    return _orig["warp"](mask, H, shape)


def dorsal(thermal, warped, *a, **kw):
    mask, H = _cap["last_warp"]
    _cap.update(dorsal_rgb=mask, H=H, thermal=thermal, warped_dorsal=warped)
    return _orig["dorsal"](thermal, warped, *a, **kw)


def make_measure(lane_ctx, core_ratio):
    def measure(**kw):
        _cap.clear()
        rec, row = _orig["measure"](**kw)
        if "H" in _cap:
            r = dict(thermal_t=kw["thermal_t"], stationary=kw["stationary"], posture=rec.get("posture"),
                     local_edge_refined=rec.get("local_edge_refined"))
            r.update(ash.analyze_one(dict(_cap, thermal_t=kw["thermal_t"]), lane_ctx, core_ratio))
            _rows.append(r)
        return rec, row
    return measure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", nargs="+", default=["Test_4", "Test_4_Back", "Test_7", "Test_7_Back"])
    ap.add_argument("--core-ratio", type=float, default=0.2)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    s7.segment_mouse_rgb, s7.warp_mask_to_thermal, s7.dorsal_surface_temperature = seg, warp, dorsal
    sessions = s7.load_sessions(str(ash.CONFIG), REPO, s7.DEFAULT_THERMAL_SEQ_ROOT, s7.DEFAULT_RGB_VIDEO_ROOT)
    ctx = ash.lane_context()
    for lane in args.lanes:
        _rows.clear()
        s7.measure_one_sample = make_measure(ctx[lane], args.core_ratio)
        s7.process_session(lane, sessions[lane], str(REPO / "shrinkTest/_stage7_scratch_shadowfree"))
        df = pd.DataFrame(_rows)
        tr = ctx[lane]["tracking"][["elapsed_time_sec", "mouse_surface_temp_mean"]]
        df = pd.merge_asof(df.sort_values("thermal_t"), tr.sort_values("elapsed_time_sec"),
                           left_on="thermal_t", right_on="elapsed_time_sec", direction="nearest", tolerance=1.0)
        df.insert(0, "lane", lane)
        df.to_csv(OUT / f"{lane}_shadowfree_samples.csv", index=False)
        print(f"[shadowfree] {lane}: {len(df)} samples", flush=True)


if __name__ == "__main__":
    main()
