"""Shadow investigation on captured samples (capture_shadow_samples.py output).

Shadow model: the mouse is black and the floor is white. Segmentation uses
|frame - background|, so a soft gray shadow passes as foreground. Ratio = frame / background:
the mouse body is very dark (low ratio); shadow/penumbra is intermediate.

For each sample:
  1. Split the production RGB dorsal mask by ratio into "core" (< CORE_RATIO) and "penumbra".
     Warp each into thermal with the production per-sample H and measure it.
     If the penumbra is shadow, it reads close to the floor ring, not the core.
  2. Re-measure dorsal three ways:
       prod        production value
       excl        production H, penumbra pixels dropped (shadow pixels only)
       excl_rereg  shadow-free mask, registration redone (centroid correction against the
                   tracker's thermal-native centroid, then local_edge_refine, both the
                   production functions), shadow pixels dropped
  3. For large events, compare each with the event's own rolling-median baseline
     (production value minus its residual).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from scripts import stage7_real_run as s7  # noqa: E402
from src.landmarks.thermal_measurement import warp_mask_to_thermal  # noqa: E402

HERE = REPO / "shrinkTest/shadow"
CONFIG = REPO / "thermalFeatures/retrack_v3_2026-10/stage7/stage7_sessions_config_retrack_v3_2026-10.json"
RING = (2, 6)


def ring_mask(mask, inner, outer):
    k = lambda r: np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    m = mask.astype(np.uint8)
    return cv2.dilate(m, k(outer)).astype(bool) & ~cv2.dilate(m, k(inner)).astype(bool)


def mean_in(img, m, min_px=5):
    return float(img[m].mean()) if m.sum() >= min_px else np.nan


def centroid(m):
    ys, xs = np.nonzero(m)
    return (xs.mean(), ys.mean()) if len(xs) else (np.nan, np.nan)


def lane_context():
    cfg = json.load(open(CONFIG))
    ctx = {}
    for lane in ["Test_3", "Test_3_Back", "Test_4", "Test_4_Back", "Test_7", "Test_7_Back"]:
        e = cfg[lane]
        tr = pd.read_csv(REPO / e["tracking_csv"])
        ctx[lane] = dict(H0=s7.load_homography(str(REPO / e["homography_json"])),
                         lookup=s7.build_thermal_native_lookup(tr), tracking=tr)
    return ctx


def analyze_one(d, ctx, core_ratio, return_masks=False):
    crop, bg = d["crop"].astype(np.float32), d["bg"].astype(np.float32)
    ratio = crop / np.maximum(bg, 1.0)
    thermal, H, dorsal = d["thermal"], d["H"], d["dorsal_rgb"].astype(bool)
    shape = thermal.shape
    core = dorsal & (ratio < core_ratio)
    pen = dorsal & ~core
    w_dorsal = warp_mask_to_thermal(dorsal, H, shape)
    w_core = warp_mask_to_thermal(core, H, shape)
    w_pen = warp_mask_to_thermal(pen, H, shape) & ~w_core
    ring_t = mean_in(thermal, ring_mask(w_dorsal, *RING))

    # Re-registration variants, same production functions:
    #   reg mask = loose (production) or loose shadow-free core; edge refine on/off;
    #   measured mask = production dorsal or its shadow-free core.
    loose = d["mask_loose"].astype(bool)
    loose_core = loose & (ratio < core_ratio)
    xy = ctx["lookup"](float(d["thermal_t"]))

    def remeasure(reg_mask, meas_mask, edge):
        if reg_mask.sum() < 20 or meas_mask.sum() < 20:
            return np.nan, None
        H1, _ = s7.registration_correction_homography(ctx["H0"], reg_mask, shape, xy)
        if edge:
            dx, dy, improved, _, _ = s7.local_edge_refine(thermal, warp_mask_to_thermal(reg_mask, H1, shape))
            if improved:
                H1 = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=np.float64) @ H1
        w = warp_mask_to_thermal(meas_mask, H1, shape)
        return mean_in(thermal, w, 10), w

    rereg, w_rr = remeasure(loose_core, core, edge=True)
    noedge, _ = remeasure(loose, dorsal, edge=False)
    shadowfree_noedge, _ = remeasure(loose_core, core, edge=False)
    prod_check, _ = remeasure(loose, dorsal, edge=True)  # should reproduce t_prod
    shift_px = float(np.hypot(*np.subtract(centroid(w_rr), centroid(w_core)))) if w_rr is not None else np.nan
    out = dict(
        w_rereg=w_rr,
        t_noedge=noedge, t_shadowfree_noedge=shadowfree_noedge, t_prod_check=prod_check,
        n_rgb_dorsal=int(dorsal.sum()), pen_frac=float(pen.sum() / max(dorsal.sum(), 1)),
        ratio_median_dorsal=float(np.median(ratio[dorsal])) if dorsal.any() else np.nan,
        t_prod=mean_in(thermal, w_dorsal, 10), t_core=mean_in(thermal, w_core), t_pen=mean_in(thermal, w_pen),
        t_ring=ring_t, t_excl=mean_in(thermal, w_core, 10), t_excl_rereg=rereg, rereg_shift_px=shift_px,
        rgb_shadow_offset_px=float(np.hypot(*np.subtract(centroid(loose), centroid(loose_core))))
        if loose_core.any() else np.nan,
    )
    if not return_masks:
        out.pop("w_rereg")
    return out


def render(d, row, core_ratio, path, ctx, tri_lane):
    crop, bg = d["crop"].astype(np.float32), d["bg"].astype(np.float32)
    ratio = crop / np.maximum(bg, 1.0)
    dorsal = d["dorsal_rgb"].astype(bool)
    loose = d["mask_loose"].astype(bool)
    ys, xs = np.nonzero(loose)
    y0, y1 = max(ys.min() - 25, 0), ys.max() + 25
    x0, x1 = max(xs.min() - 25, 0), xs.max() + 25
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8), gridspec_kw=dict(width_ratios=[1.3, 1.3, 1.0, 1.4]))
    t0 = row["thermal_t"]
    tl = tri_lane[tri_lane["thermal_t"].between(t0 - 20, t0 + 20)]
    ax[3].plot(tl["thermal_t"], tl["ring_floor_mean"], color="#bbbbbb", lw=2, label="floor ring")
    ax[3].plot(tl["thermal_t"], tl["mouse_surface_temp_mean"], color="#e07b00", lw=1.5, marker="o", ms=2,
               label="tracker ROI")
    ax[3].plot(tl["thermal_t"], tl["dorsal_orig"], color="#2370cd", lw=1.5, marker="o", ms=2, label="Stage 7 dorsal")
    ax[3].axvline(t0, color="#222222", lw=0.8, ls=":")
    ax[3].legend(frameon=False, fontsize=7)
    ax[3].set_title("±20 s context (°C)", fontsize=8)
    ax[3].tick_params(labelsize=7)
    ax[0].imshow(crop[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255)
    ax[0].contour(loose[y0:y1, x0:x1], [0.5], colors="#ffb000", linewidths=1)
    ax[0].contour(dorsal[y0:y1, x0:x1], [0.5], colors="#00b0ff", linewidths=1)
    ax[0].set_title("RGB: loose mask (orange), dorsal mask (blue)", fontsize=8)
    ax[1].imshow(np.clip(ratio[y0:y1, x0:x1], 0, 1.2), cmap="magma")
    ax[1].contour((dorsal & (ratio < core_ratio))[y0:y1, x0:x1], [0.5], colors="#00ff88", linewidths=1)
    ax[1].set_title(f"frame/background ratio; green = core (<{core_ratio})", fontsize=8)
    th = d["thermal"]
    w_d = d["warped_dorsal"].astype(bool)
    wy, wx = np.nonzero(w_d)
    if len(wy):
        ty0, ty1 = max(wy.min() - 20, 0), wy.max() + 20
        ty0, ty1 = max(wy.min() - 30, 0), min(wy.max() + 30, th.shape[0])
        tx0, tx1 = max(wx.min() - 30, 0), min(wx.max() + 30, th.shape[1])
        sub = (slice(ty0, ty1), slice(tx0, tx1))
        ax[2].imshow(th[sub], cmap="inferno", aspect="equal")
        ax[2].contour(w_d[sub], [0.5], colors="#00b0ff", linewidths=1)
        if "w_rereg" in row and isinstance(row["w_rereg"], np.ndarray):
            ax[2].contour(row["w_rereg"][sub], [0.5], colors="#00ff88", linewidths=1.2)
        xy = ctx["lookup"](float(t0))
        if xy is not None:
            ax[2].plot(xy[0] - tx0, xy[1] - ty0, "+", color="white", ms=10, mew=1.5)
    ax[2].set_title(f"thermal (+ = tracker; blue = production,\ngreen = shadow-free re-registered)\n"
                    f"prod {row['t_prod']:.1f}  shadow-free {row['t_excl_rereg']:.1f}  "
                    f"tracker {row['tracker']:.1f}", fontsize=7)
    for a in ax[:3]:
        a.set_xticks([]), a.set_yticks([])
    fig.suptitle(f"{row['lane']} t={row['thermal_t']:.1f}s  {row['cls']}  resid {row['res']:+.1f}C  "
                 f"posture {row['posture']}  edge_refined {row['local_edge_refined']}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-ratio", type=float, default=0.5)
    ap.add_argument("--render", type=int, default=0, help="QC images per class")
    ap.add_argument("--exclude", nargs="*", default=["Test_3"], help="lane prefixes to skip")
    args = ap.parse_args()
    tri = pd.read_csv(HERE / "triage_moving.csv")
    tri["key"] = tri["lane"] + "_t" + tri["thermal_t"].map(lambda t: f"{t:.1f}")
    tri = tri.set_index("key")
    ctx = lane_context()
    # Test_3: the local croppedSeqFiles crop does not match the one the v3 tracker/production
    # used (local edge-refine 99%/77% vs production 31%/27%), so it's excluded by default.
    rows = []
    files = [p for p in sorted((HERE / "npz").glob("*.npz")) if not p.stem.startswith(tuple(args.exclude))]
    for p in files:
        d = np.load(p)
        lane = p.stem.rsplit("_t", 1)[0]
        r = dict(lane=lane, thermal_t=float(d["thermal_t"]), cls=str(d["cls"]), posture=str(d["posture"]),
                 local_edge_refined=bool(d["local_edge_refined"]),
                 registration_correction_px=float(d["registration_correction_px"]))
        t = tri.loc[p.stem]
        r.update(res=t["res"], baseline=t["dorsal_orig"] - t["res"], tracker=t["mouse_surface_temp_mean"])
        r.update(analyze_one(d, ctx[lane], args.core_ratio))
        rows.append(r)
    df = pd.DataFrame(rows)
    tag = f"core{args.core_ratio:.2f}"
    df.to_csv(HERE / f"shadow_samples_{tag}.csv", index=False)

    variants = ["prod", "excl", "excl_rereg", "noedge", "shadowfree_noedge"]
    for v in variants:
        df[f"dev_{v}"] = df[f"t_{v}"] - df["baseline"]
    print(f"prod reproduction: median |t_prod_check - t_prod| = {(df.t_prod_check - df.t_prod).abs().median():.3f}C")
    df["pen_floorlike"] = (df["t_core"] - df["t_pen"]) / (df["t_core"] - df["t_ring"])
    pd.set_option("display.width", 200)
    summ = df.groupby("cls").agg(
        n=("t_prod", "size"), pen_frac=("pen_frac", "median"),
        core_minus_pen=("t_core", lambda s: np.nan), rgb_shadow_offset_px=("rgb_shadow_offset_px", "median"),
        rereg_shift_px=("rereg_shift_px", "median"),
    )
    for v in variants:
        summ[f"absdev_{v}"] = df[f"dev_{v}"].abs().groupby(df["cls"]).median()
    summ["core_minus_pen"] = (df["t_core"] - df["t_pen"]).groupby(df["cls"]).median()
    summ["pen_floorlike_median"] = df.groupby("cls")["pen_floorlike"].median()
    print(summ.round(2).to_string())
    # Independent reference: the thermal tracker's ROI (6 px disk at the deepest point of its own
    # thermal blob). Not RGB-registered, so it doesn't share Stage 7's misplacement modes. It's a
    # small disk, so it carries some floor mixing of its own; read differences as relative.
    print("\nmedian |variant - tracker ROI| (C), and implied floor fraction (variant - tracker)/(ring - tracker):")
    contrast = df["t_ring"] - df["tracker"]
    tab = {}
    for v in variants:
        err = df[f"t_{v}"] - df["tracker"]
        tab[(v, "abs_err")] = err.abs().groupby(df["cls"]).median()
        tab[(v, "floor_frac")] = (err / contrast).where(contrast.abs() > 3).groupby(df["cls"]).median()
    print(pd.DataFrame(tab).round(2).to_string())
    for v in variants[1:]:
        big = df[df.cls != "normal"]
        fixed = (big[f"dev_{v}"].abs() < 2).mean()
        print(f"{v}: big events brought within 2C of baseline: {fixed:.2f} (prod {(big['dev_prod'].abs() < 2).mean():.2f}); "
              f"normal median shift {(df[df.cls == 'normal'][f't_{v}'] - df[df.cls == 'normal']['t_prod']).median():+.2f}C")

    if args.render:
        qc = HERE / f"qc_{tag}"
        qc.mkdir(exist_ok=True)
        rng = np.random.default_rng(1)
        for cls, g in df.groupby("cls"):
            for i in rng.choice(len(g), min(args.render, len(g)), replace=False):
                row = g.iloc[i]
                d = np.load(HERE / "npz" / f"{row['lane']}_t{row['thermal_t']:.1f}.npz")
                tri_lane = tri[tri["lane"] == row["lane"]].sort_values("thermal_t")
                row = dict(row, w_rereg=analyze_one(d, ctx[row["lane"]], args.core_ratio, True)["w_rereg"])
                render(d, row, args.core_ratio, qc / f"{cls}_{row['lane']}_t{row['thermal_t']:.1f}.png",
                       ctx[row["lane"]], tri_lane)


if __name__ == "__main__":
    main()
