"""Compare original vs shrunk dorsal masks from run_shrink_test.py output.

Metrics (per lane and pooled, per variant):
  floor coupling  -- OLS slope of dorsal temp on the local floor ring just outside the mask.
                     Partial-volume edge pixels make the readout track the floor; real
                     conductive warming also does, so the slope never reaches 0 -- the drop
                     from original -> shrunk is the edge share.
  dips / spikes   -- moving samples only: residual = value - its own rolling median over
                     +/- WINDOW_S s of samples; dip < -THRESH_C, spike > +THRESH_C. Also the
                     robust SD (1.4826*MAD) of the residual.
  edge contamination -- mean (edge-band - core) vs (ring - core): if the outer 20% of the
                     mask is pulled toward the floor, edge-band minus keep80 scales with
                     ring minus keep80.
Outputs: shrinkTest/results/*.csv, *.png/*.pdf, summary.md
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
WINDOW_S = 10.0
THRESH_C = 1.5
VARIANTS = ["dorsal_orig", "dorsal_keep90", "dorsal_keep80", "dorsal_keep70", "dorsal_keep50"]
LABELS = {"dorsal_orig": "original (100%)", "dorsal_keep90": "inner 90%", "dorsal_keep80": "inner 80%",
          "dorsal_keep70": "inner 70%", "dorsal_keep50": "inner 50%"}
COLORS = {"dorsal_orig": "#5f5f5f", "dorsal_keep90": "#84b9f3", "dorsal_keep80": "#338ced",
          "dorsal_keep70": "#1b64be", "dorsal_keep50": "#0e3d7e"}


def load():
    frames = [pd.read_csv(p) for p in sorted((HERE / "samples").glob("*_shrink_samples.csv"))]
    df = pd.concat(frames, ignore_index=True)
    return df.dropna(subset=VARIANTS + ["ring_floor_mean"]).sort_values(["lane", "thermal_t"])


def rolling_residual(t, v, window=WINDOW_S):
    res = np.empty_like(v)
    for i, ti in enumerate(t):
        sel = np.abs(t - ti) <= window
        res[i] = v[i] - np.median(v[sel])
    return res


def slope(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return np.polyfit(x[ok], y[ok], 1)[0] if ok.sum() > 5 else np.nan


def per_lane_metrics(df):
    rows = []
    for lane, g in df.groupby("lane"):
        mv = g[~g["stationary"].astype(bool)]
        for v in VARIANTS:
            r = dict(lane=lane, variant=v, n_all=len(g), n_moving=len(mv),
                     floor_slope_all=slope(g["ring_floor_mean"].values, g[v].values),
                     floor_slope_moving=slope(mv["ring_floor_mean"].values, mv[v].values),
                     mean_c=g[v].mean())
            if len(mv) > 5:
                res = rolling_residual(mv["thermal_t"].values, mv[v].values)
                r.update(dips=int((res < -THRESH_C).sum()), spikes=int((res > THRESH_C).sum()),
                         resid_robust_sd=1.4826 * np.median(np.abs(res - np.median(res))))
            rows.append(r)
    return pd.DataFrame(rows)


def paired_events(df):
    """Samples the ORIGINAL calls a dip/spike: how much of the event survives each shrink?"""
    rows = []
    for lane, g in df.groupby("lane"):
        mv = g[~g["stationary"].astype(bool)].copy()
        if len(mv) <= 5:
            continue
        for v in VARIANTS:
            mv[f"res_{v}"] = rolling_residual(mv["thermal_t"].values, mv[v].values)
        ev = mv[np.abs(mv["res_dorsal_orig"]) > THRESH_C]
        for _, e in ev.iterrows():
            r = dict(lane=lane, thermal_t=e["thermal_t"], kind="dip" if e["res_dorsal_orig"] < 0 else "spike",
                     ring_minus_orig=e["ring_floor_mean"] - e["dorsal_orig"], n_px=e["n_px"])
            r.update({f"res_{v}": e[f"res_{v}"] for v in VARIANTS})
            rows.append(r)
    return pd.DataFrame(rows)


def fig_metrics(m):
    pooled = m.groupby("variant").agg(dips=("dips", "sum"), spikes=("spikes", "sum"),
                                      slope=("floor_slope_moving", "median"),
                                      sd=("resid_robust_sd", "median")).reindex(VARIANTS)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    x = np.arange(len(VARIANTS))
    cols = [COLORS[v] for v in VARIANTS]
    for ax, col, title in [(axes[0], "slope", "Floor coupling (moving)\nmedian slope across lanes, °C/°C"),
                           (axes[1], "sd", "Moving-sample jitter\nmedian robust SD of residual, °C")]:
        ax.bar(x, pooled[col], color=cols, width=0.7)
        ax.set_title(title, fontsize=10)
    w = 0.38
    axes[2].bar(x - w / 2, pooled["dips"], w, color=cols, label="dips")
    axes[2].bar(x + w / 2, pooled["spikes"], w, color=cols, hatch="///", edgecolor="white", label="spikes")
    axes[2].set_title(f"Moving dips / spikes (|resid| > {THRESH_C} °C)\nall 6 lanes, count", fontsize=10)
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xticks(x, [LABELS[v].replace(" (100%)", "") for v in VARIANTS], rotation=30, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig1_metrics_by_shrink")


def fig_scatter(df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, v in zip(axes, ["dorsal_orig", "dorsal_keep70"]):
        d = df[~df["stationary"].astype(bool)]
        ax.scatter(d["ring_floor_mean"], d[v], s=8, alpha=0.35, color=COLORS[v], lw=0)
        s, b = np.polyfit(d["ring_floor_mean"], d[v], 1)
        xx = np.linspace(d["ring_floor_mean"].min(), d["ring_floor_mean"].max(), 2)
        ax.plot(xx, s * xx + b, color="#222222", lw=2)
        ax.set_title(f"{LABELS[v]}: pooled slope {s:.2f}", fontsize=10)
        ax.set_xlabel("local floor ring just outside mask (°C)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("dorsal surface temp (°C), moving samples")
    fig.tight_layout()
    save(fig, "fig2_floor_coupling_scatter")


def fig_timecourse(df, events):
    """Lane with the most original-mask events: a window around its largest dip."""
    if events.empty:
        return
    lane = events["lane"].value_counts().index[0]
    e = events[events["lane"] == lane].sort_values("res_dorsal_orig").iloc[0]
    g = df[(df["lane"] == lane) & (df["thermal_t"].between(e["thermal_t"] - 60, e["thermal_t"] + 60))]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(g["thermal_t"], g["ring_floor_mean"], color="#bbbbbb", lw=2, label="local floor ring")
    for v in ["dorsal_orig", "dorsal_keep80", "dorsal_keep50"]:
        ax.plot(g["thermal_t"], g[v], color=COLORS[v], lw=2, marker="o", ms=3, label=LABELS[v])
    ax.set_title(f"{lane}: ±60 s around the largest original-mask dip", fontsize=10)
    ax.set_xlabel("thermal time (s)")
    ax.set_ylabel("°C")
    ax.legend(frameon=False, fontsize=8, ncol=4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig3_example_timecourse")


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=150)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    df = load()
    m = per_lane_metrics(df)
    m.to_csv(OUT / "metrics_by_lane_variant.csv", index=False)
    ev = paired_events(df)
    ev.to_csv(OUT / "original_events_paired.csv", index=False)

    core = df["dorsal_keep80"]
    contam = pd.DataFrame(dict(lane=df["lane"], edge_minus_core=df["edge_band20_mean"] - core,
                               ring_minus_core=df["ring_floor_mean"] - core))
    contam_slope = {lane: slope(g["ring_minus_core"].values, g["edge_minus_core"].values)
                    for lane, g in contam.groupby("lane")}

    fig_metrics(m)
    fig_scatter(df)
    fig_timecourse(df, ev)

    pooled = m.groupby("variant").agg(dips=("dips", "sum"), spikes=("spikes", "sum"),
                                      floor_slope_moving_median=("floor_slope_moving", "median"),
                                      resid_robust_sd_median=("resid_robust_sd", "median"),
                                      mean_c_median=("mean_c", "median")).reindex(VARIANTS)
    shift = {v: (df[v] - df["dorsal_orig"]).describe()[["mean", "50%", "std"]].round(3).to_dict() for v in VARIANTS[1:]}
    ev_summary = ev.groupby("kind")[[f"res_{v}" for v in VARIANTS]].median().round(2) if not ev.empty else pd.DataFrame()
    with open(OUT / "summary.md", "w") as f:
        f.write(f"# Dorsal mask shrink test\n\nSamples with valid dorsal + ring: {len(df)} "
                f"({(~df['stationary'].astype(bool)).sum()} moving) across {df['lane'].nunique()} lanes.\n"
                f"Median warped mask size {df['n_px'].median():.0f} px; median max edge distance "
                f"{df['max_edge_dist_px'].median():.1f} px.\n\n## Pooled metrics\n\n{pooled.round(3).to_string()}\n\n"
                f"## Per lane\n\n{m.round(3).to_string(index=False)}\n\n"
                f"## Shift vs original (shrunk - original, °C)\n\n{pd.DataFrame(shift).to_string()}\n\n"
                f"## Original-mask events: median residual under each variant\n\n{ev_summary.to_string()}\n\n"
                f"## Edge contamination: slope of (edge band - core) on (ring - core), per lane\n\n"
                f"{pd.Series(contam_slope).round(3).to_string()}\n")
    print(open(OUT / "summary.md").read())


if __name__ == "__main__":
    main()
