"""
Paper overview / QC figure panels (homography, synced tracking, multimodal diagnostic).

Outputs go to paperFigures/overview_quality_control/. Every panel reads one data
version (retrack_v3_2026-10: tracking, bouts, Stage 7) and one lane, so panels agree.

    python scripts/make_overview_qc_figures.py candidates   # contact sheet to pick a frame
    python scripts/make_overview_qc_figures.py homography --t 1168
    python scripts/make_overview_qc_figures.py tracking --t 1168
    python scripts/make_overview_qc_figures.py diagnostic
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.seq_io import SeqReader, read_planck_constants, raw_to_celsius
from src.landmarks.video_io import SequentialFrameReader
from src.landmarks.webcam_preprocessing import split_track_crops, detect_track_split_row, LANE_TOP
from src.landmarks.registration import apply_homography
from src.landmarks.outputs import thermal_time_to_rgb_time
from stage7_real_run import load_sessions, DEFAULT_THERMAL_SEQ_ROOT, DEFAULT_RGB_VIDEO_ROOT, THERMAL_FPS

DATA_VERSION = "retrack_v3_2026-10"
DATA_DIR = REPO / "thermalFeatures" / DATA_VERSION
CONFIG = DATA_DIR / "stage7" / f"stage7_sessions_config_{DATA_VERSION}.json"
SESSION_KEY = "Test_7"  # 08-07-25_4541_F_4540_B_Test7-020, Front lane (individually clicked homography)
OUT = REPO / "paperFigures" / "overview_quality_control"

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "Arial", "font.size": 8})


def load_cfg():
    return load_sessions(str(CONFIG), REPO, DEFAULT_THERMAL_SEQ_ROOT, DEFAULT_RGB_VIDEO_ROOT)[SESSION_KEY]


def homography(cfg):
    d = json.load(open(REPO / cfg["homography_json"]))
    return np.array(d["H"], dtype=float), d


def read_thermal(cfg, times):
    planck = read_planck_constants(cfg["thermal_seq"])
    with SeqReader(cfg["thermal_seq"]) as r:
        return {t: raw_to_celsius(r.read_frame(int(round(t * THERMAL_FPS))), planck) for t in times}


def read_rgb_lane(cfg, times):
    """Lane crop (BGR->RGB) at each thermal time, read sequentially (cv2 seeks land late on these mp4s)."""
    reader = SequentialFrameReader(cfg["rgb_video"])
    ok, first = reader.read(0)
    split_row = detect_track_split_row(cv2.cvtColor(first, cv2.COLOR_BGR2GRAY))
    out = {}
    for t in sorted(times):
        idx = int(round(thermal_time_to_rgb_time(t, cfg["sync_result"]) * reader.fps))
        ok, frame = reader.read(idx)
        top, bottom = split_track_crops(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), split_row=split_row)
        out[t] = top if cfg["track"] == LANE_TOP else bottom
    return out, split_row


def grid_lines_thermal(shape, nx=8, ny=2, n_pts=60):
    """Arena grid defined in thermal pixel space: (x-lines, y-lines), each an (n,2) xy polyline."""
    h, w = shape
    xs = np.linspace(0, w - 1, nx + 1)
    ys = np.linspace(0, h - 1, ny + 1)
    vlines = [np.column_stack([np.full(n_pts, x), np.linspace(0, h - 1, n_pts)]) for x in xs]
    hlines = [np.column_stack([np.linspace(0, w - 1, n_pts), np.full(n_pts, y)]) for y in ys]
    return vlines, hlines


def draw_grid(ax, vlines, hlines, Hmap=None, lw=0.8):
    """Vertical lines colored along the gradient axis so the mapping (and its flip) is readable."""
    cols = plt.cm.viridis(np.linspace(0, 1, len(vlines)))
    for line, c in zip(vlines, cols):
        p = apply_homography(Hmap, line) if Hmap is not None else line
        ax.plot(p[:, 0], p[:, 1], color=c, lw=lw)
    for line in hlines:
        p = apply_homography(Hmap, line) if Hmap is not None else line
        ax.plot(p[:, 0], p[:, 1], color="white", lw=lw * 0.8, ls="--")


def stage7_frames(cfg):
    f = pd.read_csv(DATA_DIR / "stage7" / "landmark_outputs" / f"{cfg['session_label']}_{cfg['track']}_frame_output.csv")
    return f


def cmd_candidates(args):
    cfg = load_cfg()
    H, _ = homography(cfg)
    times = args.times
    therm = read_thermal(cfg, times)
    rgb, _ = read_rgb_lane(cfg, times)
    s7 = stage7_frames(cfg).set_index("elapsed_time_thermal_sec")
    Hinv = np.linalg.inv(H)
    fig, axes = plt.subplots(len(times), 2, figsize=(11, 1.6 * len(times)), gridspec_kw={"width_ratios": [1.2, 1]})
    for row, t in zip(axes, times):
        th = therm[t]
        vl, hl = grid_lines_thermal(th.shape)
        row[0].imshow(rgb[t])
        draw_grid(row[0], vl, hl, Hinv)
        row[1].imshow(th, cmap="inferno", vmin=15, vmax=40, aspect="auto")
        draw_grid(row[1], vl, hl)
        info = s7.loc[t] if t in s7.index else None
        lab = f"t={t:g}s" + (f"  {info.posture}  dorsal={info.mouse_surface_temp_mean_c:.1f}C" if info is not None else "")
        row[0].set_title(lab, fontsize=7, loc="left")
        for a in row:
            a.axis("off")
    fig.suptitle(f"{cfg['session_label']} {cfg['track']} — candidate frames (grid in thermal px, mapped to RGB by H^-1)")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "candidates_homography_frames.png", dpi=150)
    fig.savefig(OUT / "candidates_homography_frames.pdf")
    print("wrote", OUT / "candidates_homography_frames.png")


def cmd_homography(args):
    """Same instant in both cameras: clicked correspondences, a shared arena grid, and RGB warped by H."""
    cfg = load_cfg()
    H, hj = homography(cfg)
    t = args.t
    th = read_thermal(cfg, [t])[t]
    rgb = read_rgb_lane(cfg, [t])[0][t]
    Hinv = np.linalg.inv(H)
    vl, hl = grid_lines_thermal(th.shape)
    rp, tp = np.array(hj["rgb_points"]), np.array(hj["thermal_points"])
    tp_corr = apply_homography(H, rp)  # where the analysis H puts the clicked RGB points
    # Rows 1-2 show the calibration fit itself (clicked points + grid agree); row 3 warps with the
    # analysis H = calibration fit + constant translation correction (see the homography JSON).
    H_fit = np.array(hj.get("H_uncorrected", hj["H"]), dtype=float)

    W, L, gap, title = 6.4, 0.35, 0.12, 0.22  # inches
    hs = [W * rgb.shape[0] / rgb.shape[1], W * th.shape[0] / th.shape[1], W * th.shape[0] / th.shape[1]]
    fig_h = sum(hs) + 3 * (gap + title) + 0.1
    fig = plt.figure(figsize=(7.2, fig_h))
    axes, top = [], fig_h - title
    for h in hs:
        axes.append(fig.add_axes([L / 7.2, (top - h) / fig_h, W / 7.2, h / fig_h]))
        top -= h + gap + title
    a0, a1, a2 = axes

    a0.imshow(rgb)
    draw_grid(a0, vl, hl, np.linalg.inv(H_fit), lw=0.9)
    a0.scatter(rp[:, 0], rp[:, 1], s=28, facecolors="none", edgecolors="cyan", lw=1.2, zorder=4)
    for i, (x, y) in enumerate(rp, 1):
        a0.text(x + 12, y - 10, str(i), color="cyan", fontsize=7, weight="bold")
    a0.set_title("RGB webcam (lane crop) — clicked calibration points, arena grid mapped by H$^{-1}$", fontsize=7.5, loc="left")

    im = a1.imshow(th, cmap="inferno", vmin=15, vmax=45)
    draw_grid(a1, vl, hl, lw=0.9)
    a1.scatter(tp[:, 0], tp[:, 1], s=28, facecolors="none", edgecolors="cyan", lw=1.2, zorder=4, clip_on=False)
    for i, (x, y) in enumerate(tp, 1):
        a1.text(x + (6 if x < 300 else -14), y + (-3 if y > 20 else 9), str(i), color="cyan", fontsize=7, weight="bold")
    a1.set_title(f"Thermal camera (same instant, t = {t:g} s) — matching points; arena grid in thermal pixels", fontsize=7.5, loc="left")
    pos = a1.get_position()
    cax = fig.add_axes([pos.x1 + 0.01, pos.y0, 0.012, pos.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("°C", fontsize=7); cb.ax.tick_params(labelsize=6)

    warped = cv2.warpPerspective(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), H, (th.shape[1], th.shape[0]))
    a2.imshow(th, cmap="inferno", vmin=15, vmax=45)
    a2.imshow(warped, cmap="gray", alpha=0.55)
    draw_grid(a2, vl, hl, lw=0.6)
    a2.set_title(f"RGB warped into thermal coordinates by H (overlaid on thermal)  ·  fit RMSE {hj['rmse_px']:.2f} thermal px, "
                 f"n = {len(rp)} points", fontsize=7.5, loc="left")
    for a in (a0, a1, a2):
        a.set_xticks([]); a.set_yticks([])
    a1.set_xlim(-6, th.shape[1] + 5); a1.set_ylim(th.shape[0] + 4, -5)
    stem = OUT / f"homography_schematic_{cfg['session_label']}_{cfg['track']}_t{t:g}"
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")
    print("wrote", stem, "| max |clicked - H(rgb)| thermal px:", np.abs(tp_corr - tp).max().round(2))


def measure_at(cfg, t):
    """Stage 7's per-sample path (stage7_real_run.measure_one_sample) at one time, keeping the masks
    for drawing. Mirrors qc_shared.compute_candidates but reads the RGB frame sequentially."""
    from src.landmarks.rgb_landmarks import RgbBackgroundModel, segment_mouse_rgb, extract_mouse_detection
    from src.landmarks.thermal_measurement import (anterior_region_mask, dorsal_surface_mask, proximal_tail_points,
        warp_mask_to_thermal, warp_points_xy, warm_spot_temperature, dorsal_surface_temperature, tail_base_delta_t)
    from stage7_real_run import (build_thermal_native_lookup, registration_correction_homography, local_edge_refine,
        MIN_AREA, MAX_AREA, SAMPLE_RADIUS_PX, FLOOR_INNER_RADIUS_PX, FLOOR_OUTER_RADIUS_PX, MAX_PRUNE_PX, DORSAL_STRICT_SIGMA)

    H, _ = homography(cfg)
    th = read_thermal(cfg, [t])[t]
    lanes, split_row = read_rgb_lane(cfg, [t])
    crop_rgb = lanes[t]
    crop = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    cap = cv2.VideoCapture(cfg["rgb_video"])
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    bg = []
    for idx in np.linspace(0, n - 1, 30, dtype=int):  # background model: approximate positions are fine
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, fr = cap.read()
        if ok:
            top, bottom = split_track_crops(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), split_row=split_row)
            bg.append(top if cfg["track"] == LANE_TOP else bottom)
    cap.release()
    bg_model = RgbBackgroundModel.build(bg)

    mask = segment_mouse_rgb(crop, bg_model, min_area=MIN_AREA, max_area=MAX_AREA)
    dsrc = segment_mouse_rgb(crop, bg_model, min_area=MIN_AREA, max_area=MAX_AREA, threshold_sigma=DORSAL_STRICT_SIGMA)
    dsrc = mask if dsrc is None else dsrc
    det = extract_mouse_detection(mask, MIN_AREA, MAX_AREA, max_prune_px=MAX_PRUNE_PX)
    if det is None or det.posture != "extended":
        raise SystemExit(f"t={t}: posture {getattr(det, 'posture', None)} -- pick an extended-posture frame")
    lm = det.landmarks
    track = pd.read_csv(REPO / cfg["tracking_csv"])
    Hs, corr = registration_correction_homography(H, mask, th.shape, build_thermal_native_lookup(track)(t))
    wa = warp_mask_to_thermal(mask, Hs, th.shape)
    dx, dy, improved, _, _ = local_edge_refine(th, wa)
    if improved:
        Hs = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], float) @ Hs
        wa = warp_mask_to_thermal(mask, Hs, th.shape)
    anterior = anterior_region_mask(dsrc, lm.path_nose_to_tail[: lm.tail_base_index + 1])
    dorsal = dorsal_surface_mask(dsrc, lm.path_nose_to_tail, lm.tail_base_index)
    prox = proximal_tail_points(lm.tail_centerline)
    w_ant = warp_mask_to_thermal(anterior, Hs, th.shape)
    w_dor = warp_mask_to_thermal(dorsal, Hs, th.shape)
    tail = tail_base_delta_t(th, Hs, prox, sample_radius_px=SAMPLE_RADIUS_PX, floor_inner_radius_px=FLOOR_INNER_RADIUS_PX,
                             floor_outer_radius_px=FLOOR_OUTER_RADIUS_PX, animal_mask_thermal=wa)
    w_prox = warp_points_xy(prox, Hs)
    row = track.iloc[(track["elapsed_time_sec"] - t).abs().argmin()]
    return dict(th=th, crop=crop_rgb, mask=mask, dorsal=dorsal, anterior=anterior, centerline=lm.tail_centerline,
                prox=prox, nose=lm.nose_point, Hs=Hs, wa=wa, w_ant=w_ant, w_dor=w_dor, w_prox=w_prox,
                warm=warm_spot_temperature(th, w_ant), dorsal_c=dorsal_surface_temperature(th, w_dor).mean_c,
                tail=tail, corr=corr, edge=improved, track_row=row,
                radii=(SAMPLE_RADIUS_PX, FLOOR_INNER_RADIUS_PX, FLOOR_OUTER_RADIUS_PX))


def _contours(ax, mask, **kw):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in cs:
        c = np.vstack([c[:, 0], c[:1, 0]])
        ax.plot(c[:, 0], c[:, 1], **kw)


def _fill(ax, mask, rgba):
    ov = np.zeros((*mask.shape, 4)); ov[mask] = rgba
    ax.imshow(ov, interpolation="nearest")


def cmd_tracking(args):
    """Synced RGB + thermal at one instant: thermal-tracker ROIs and homography-based measurement regions."""
    cfg = load_cfg()
    m = measure_at(cfg, args.t)
    th, crop, r = m["th"], m["crop"], m["track_row"]
    blue = (0.15, 0.45, 1.0, 0.45)

    fig = plt.figure(figsize=(7.2, 4.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[crop.shape[0] / crop.shape[1] * 2, th.shape[0] / th.shape[1] * 2, 1.0],
                          hspace=0.3, wspace=0.08)
    aR, aT = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, :])
    zR, zT = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])

    ys, xs = np.where(m["mask"]); pad = 40
    boxR = (xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad)
    tys, txs = np.where(m["wa"]); tpad = 12
    boxT = (max(txs.min() - tpad, 0), min(txs.max() + tpad, th.shape[1] - 1), max(tys.min() - tpad, 0), min(tys.max() + tpad, th.shape[0] - 1))

    for ax, zoom in ((aR, False), (zR, True)):
        ax.imshow(crop)
        _contours(ax, m["mask"], color="lime", lw=0.8)
        if zoom:
            _fill(ax, m["dorsal"], blue)
            _contours(ax, m["anterior"], color="white", lw=1.0, ls="--")
            cl, pr = np.array(m["centerline"]), np.array(m["prox"])
            ax.plot(cl[:, 1], cl[:, 0], color="yellow", lw=1.0)
            ax.plot(pr[:, 1], pr[:, 0], color="magenta", lw=2.0)
            ax.plot(m["nose"][1], m["nose"][0], "o", ms=4, color="cyan", mec="k", mew=0.5)
            ax.set_xlim(boxR[0], boxR[1]); ax.set_ylim(boxR[3], boxR[2])
        else:
            ax.add_patch(plt.Rectangle((boxR[0], boxR[2]), boxR[1] - boxR[0], boxR[3] - boxR[2], fill=False, ec="w", lw=0.8))

    for ax, zoom in ((aT, False), (zT, True)):
        im = ax.imshow(th, cmap="inferno", vmin=15, vmax=45, interpolation="nearest")
        _contours(ax, m["wa"], color="lime", lw=0.8)
        ax.add_patch(plt.Circle((r.mouse_roi_center_x, r.mouse_roi_center_y), r.mouse_roi_radius_px, fill=False, ec="cyan", lw=1.0))
        if zoom:
            _fill(ax, m["w_dor"], blue)
            _contours(ax, m["w_ant"], color="white", lw=1.0, ls="--")
            rs, ri, ro = m["radii"]
            for x, y in m["w_prox"]:
                ax.add_patch(plt.Circle((x, y), rs, fill=False, ec="magenta", lw=0.8))
            cx, cy = m["w_prox"].mean(axis=0)
            for rad in (ri, ro):
                ax.add_patch(plt.Circle((cx, cy), rad, fill=False, ec="magenta", lw=0.6, ls="--"))
            ax.set_xlim(boxT[0], boxT[1]); ax.set_ylim(boxT[3], boxT[2])
        else:
            ax.add_patch(plt.Rectangle((boxT[0], boxT[2]), boxT[1] - boxT[0], boxT[3] - boxT[2], fill=False, ec="w", lw=0.8))
        # thermal camera is rotated 180° relative to the webcam: invert both axes so the panels read the same way
        ax.invert_xaxis(); ax.invert_yaxis()
    for ax in (aR, aT, zR, zT):
        ax.set_xticks([]); ax.set_yticks([])

    aR.set_title(f"RGB webcam, t = {args.t:g} s (thermal clock; RGB frame via sync offset {cfg['sync_result'].offset_sec:+.2f} s)", fontsize=7.5, loc="left")
    aT.set_title("Thermal camera, same instant (shown rotated 180° to match the webcam)", fontsize=7.5, loc="left")
    zR.set_title("RGB: body mask, dorsal surface, warm-spot region, tail", fontsize=7, loc="left")
    zT.set_title("Thermal: same regions mapped by H + thermal-tracker ROIs", fontsize=7, loc="left")
    tl = m["tail"]
    fig.text(0.5, 0.075,
             f"Homography-based: dorsal surface {m['dorsal_c']:.1f} °C · warm spot {m['warm']:.1f} °C · tail {tl.tail_temp_c:.1f} °C, "
             f"local floor {tl.floor_temp_c:.1f} °C (ΔT {tl.delta_t_c:+.1f} °C)   |   thermal tracking: mouse ROI "
             f"{r.mouse_surface_temp_mean:.1f} °C, floor ROI {r.floor_temp_mean:.1f} °C",
             ha="center", fontsize=6.5)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color="lime", label="RGB body mask (→ thermal via H)"),
               Patch(fc=blue, label="dorsal surface"),
               Line2D([], [], color="white", ls="--", label="warm-spot (anterior) region"),
               Line2D([], [], color="yellow", label="tail centerline"),
               Line2D([], [], color="magenta", lw=2, label="proximal tail sample; dashed = local floor annulus"),
               Line2D([], [], color="cyan", label="thermal tracker: mouse ROI (floor = same footprint, background model)")]
    leg = fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=6, frameon=True, bbox_to_anchor=(0.5, 0.065))
    leg.get_frame().set_facecolor("0.5")
    for txt in leg.get_texts():
        txt.set_color("white")
    stem = OUT / f"tracking_sync_rois_{cfg['session_label']}_{cfg['track']}_t{args.t:g}"
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")
    print("wrote", stem, "| registration corr", m["corr"], "edge refined", m["edge"])


C_THERMAL, C_RGB, C_FLOOR, C_MOUSE, C_DORSAL, C_WARM, C_TAIL = (
    "#222222", "#e8851a", "#2f62d6", "#d6452f", "#7a0f0f", "#c99a00", "#b0179b")


def load_tracking(cfg):
    from src.analysis_config import AnalysisConfig
    from src.velocity import compute_velocity
    acfg = AnalysisConfig.load(str(REPO / "analysis_config.json"))
    df = compute_velocity(pd.read_csv(REPO / cfg["tracking_csv"]), acfg.bouts)
    bt = pd.read_csv(DATA_DIR / "retrack" / "bout_table.csv")
    stem = Path(cfg["tracking_csv"]).name.replace("_tracking_every10frames.csv", "")
    bouts = bt[bt["video_file"].str.replace(".seq", "", regex=False).str.endswith(stem)]
    return df, bouts, acfg.bouts.stationary_velocity_threshold_px_per_s


def rgb_track_thermal(cfg, H):
    """RGB-only centroid track (landmark_outputs/*_rgb_track.csv), warped by the session H and
    put on the thermal clock with the session sync -- independent of the thermal tracker."""
    r = pd.read_csv(REPO / "landmark_outputs" / f"{cfg['session_label']}_{cfg['track']}_rgb_track.csv")
    r = r.dropna(subset=["rgb_centroid_x", "rgb_centroid_y"])
    xy = apply_homography(H, r[["rgb_centroid_x", "rgb_centroid_y"]].to_numpy())
    sr = cfg["sync_result"]
    t = (r["rgb_time_sec"].to_numpy() - sr.offset_sec) / (1 + sr.drift_slope)
    return pd.DataFrame({"t": t, "x": xy[:, 0], "y": xy[:, 1]})


def cmd_diagnostic(args):
    cfg = load_cfg()
    H, _ = homography(cfg)
    df, bouts, vthresh = load_tracking(cfg)
    s7 = stage7_frames(cfg)
    rgb = rgb_track_thermal(cfg, H)
    rgb = rgb[(rgb.t >= cfg["entry_time_thermal_sec"]) & (rgb.x.between(-20, 432))]
    t = df["elapsed_time_sec"]
    t_rgb_end = float(rgb.t.max())
    rgb_gap = t.max() - t_rgb_end > 30  # only mark a real RGB-less tail of the session
    ok = s7["qc_flag"].eq("ok")

    fig, axes = plt.subplots(6, 1, figsize=(7.2, 7.4), sharex=True,
                             gridspec_kw={"height_ratios": [2.4, 1.4, 0.35, 2.0, 1.1, 1.1], "hspace": 0.12})
    for ax in axes:
        for _, b in bouts.iterrows():
            ax.axvspan(b.bout_start_sec, b.bout_end_sec, color="steelblue", alpha=0.18, lw=0)
        if ax is not axes[2]:
            ax.spines[["top", "right"]].set_visible(False)
        if ax is not axes[2] and rgb_gap:
            ax.axvspan(t_rgb_end, t.max(), color="0.85", alpha=0.6, lw=0, hatch="///", ec="0.7")
            ax.spines[["top", "right"]].set_visible(False)

    ax = axes[0]
    ax.scatter(t, df["mouse_centroid_x"], s=1.5, c=C_THERMAL, lw=0, label="thermal tracking", rasterized=True)
    ax.scatter(rgb.t, rgb.x, s=1.5, c=C_RGB, lw=0, alpha=0.8, label="RGB tracking → homography", rasterized=True)
    ax.set_ylabel("Position along\ngradient (thermal px)")
    ax.set_ylim(-10, 425)
    ax.legend(loc="upper left", fontsize=6.5, markerscale=4, frameon=False, ncol=2, bbox_to_anchor=(0, 1.12))
    if rgb_gap:
        ax.text(t_rgb_end + 15, 400, "RGB video ended:\nno homography-based\nmeasurements", fontsize=6, va="top", color="0.35")

    ax = axes[1]
    ax.plot(t, df["velocity_smooth_px_s"], lw=0.5, color="#7b2d8e")
    ax.axhline(vthresh, color="red", lw=0.8, ls="--")
    ax.text(t.min(), vthresh + 2, f"{vthresh:g} px/s", color="red", fontsize=6)
    ax.set_ylabel("Velocity\n(px/s)")

    ax = axes[2]
    ax.axhspan(0, 1, color="lightgray")
    for _, b in bouts.iterrows():
        ax.axvspan(b.bout_start_sec, b.bout_end_sec, color="mediumseagreen")
    ax.set_yticks([0.5]); ax.set_yticklabels(["State"]); ax.set_ylim(0, 1)
    for s in ax.spines.values():
        s.set_visible(False)

    ax = axes[3]
    ax.plot(t, df["floor_temp_mean"], lw=0.5, color=C_FLOOR, label="floor (thermal tracking)")
    ax.plot(t, df["mouse_surface_temp_mean"], lw=0.5, color=C_MOUSE, label="mouse surface (thermal tracking)")
    ts = s7["elapsed_time_thermal_sec"]
    ax.scatter(ts[ok], s7.loc[ok, "mouse_surface_temp_mean_c"], s=4, c=C_DORSAL, lw=0, label="dorsal surface (homography)", zorder=3)
    ax.scatter(ts[~ok], s7.loc[~ok, "mouse_surface_temp_mean_c"], s=4, facecolors="none", edgecolors=C_DORSAL, lw=0.4, zorder=3)
    ax.set_ylabel("Temperature\n(°C)")
    ax.set_ylim(5, 56)
    ax.legend(loc="upper left", fontsize=6, frameon=False, ncol=3, markerscale=2, borderaxespad=0.1)

    ax = axes[4]
    w = s7["warm_spot_temp_c"].notna()
    ax.scatter(ts[w], s7.loc[w, "warm_spot_temp_c"], s=5, c=C_WARM, lw=0)
    ax.set_ylabel("Warm spot\n(°C)")

    ax = axes[5]
    d = s7["tail_delta_t_c"].notna()
    ax.axhline(0, color="0.6", lw=0.5)
    ax.scatter(ts[d & ok], s7.loc[d & ok, "tail_delta_t_c"], s=4, c=C_TAIL, lw=0)
    ax.scatter(ts[d & ~ok], s7.loc[d & ~ok, "tail_delta_t_c"], s=4, facecolors="none", edgecolors=C_TAIL, lw=0.4)
    ax.set_ylabel("Tail − floor\nΔT (°C)")
    ax.set_xlabel("Time (s)")
    ax.set_xlim(t.min() - 10, t.max() + 10)

    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    n_th = int(df["mouse_surface_temp_mean"].notna().sum())
    fig.suptitle(f"{cfg['session_label']} {'Front' if cfg['track'] == 'F' else 'Back'}  ·  thermal tracking n={n_th}, "
                 f"homography samples n={len(s7)} (warm spot {int(w.sum())}, tail ΔT {int(d.sum())})  ·  "
                 f"open = failed QC  ·  {DATA_VERSION}", fontsize=6.5, y=0.93)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"multimodal_diagnostic_{cfg['session_label']}_{cfg['track']}"
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")
    print("wrote", stem)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--times", type=float, nargs="+", default=[135.0, 397.0, 1006.0, 1168.0, 1392.0, 1424.5])
    sub.add_parser("diagnostic")
    for name in ("homography", "tracking"):
        sub.add_parser(name).add_argument("--t", type=float, default=1168.0, help="thermal-clock time (s)")
    args = p.parse_args(argv)
    {"candidates": cmd_candidates, "diagnostic": cmd_diagnostic,
     "homography": cmd_homography, "tracking": cmd_tracking}[args.cmd](args)


if __name__ == "__main__":
    main()
