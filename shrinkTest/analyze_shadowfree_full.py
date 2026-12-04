"""Tracker-independent comparison of production vs shadow-free registration over full time series.

Per lane and variant, over moving samples:
  floor slope     OLS slope of dorsal temp on the local floor ring (ring around the production mask)
  dips / spikes   |value - its own +/-10 s rolling median| > 1.5 C (same rule as the shrink test)
  robust SD       1.4826 * MAD of that residual
Also the tracker-referenced error, reported separately because it shares the tracker anchor.
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_shrink import rolling_residual, slope, THRESH_C  # noqa: E402

VARIANTS = {"t_prod": "production", "t_noedge": "edge refine off", "t_excl_rereg": "shadow-free re-registered"}
COLORS = {"t_prod": "#5f5f5f", "t_noedge": "#84b9f3", "t_excl_rereg": "#1b64be"}
OUT = HERE / "shadow/results"


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.concat(pd.read_csv(p) for p in sorted((HERE / "shadow/full").glob("*_shadowfree_samples.csv")))
    df = df.dropna(subset=list(VARIANTS) + ["t_ring"]).sort_values(["lane", "thermal_t"])
    rows = []
    for lane, g in df.groupby("lane"):
        mv = g[~g["stationary"].astype(bool)]
        for v in VARIANTS:
            res = rolling_residual(mv["thermal_t"].values, mv[v].values)
            err = mv[v] - mv["mouse_surface_temp_mean"]
            rows.append(dict(lane=lane, variant=VARIANTS[v], n_moving=len(mv),
                             floor_slope=slope(mv["t_ring"].values, mv[v].values),
                             dips=int((res < -THRESH_C).sum()), spikes=int((res > THRESH_C).sum()),
                             resid_robust_sd=1.4826 * np.median(np.abs(res - np.median(res))),
                             mean_c=mv[v].mean(), median_abs_err_vs_tracker=err.abs().median()))
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "full_timeseries_metrics.csv", index=False)
    pooled = m.groupby("variant", sort=False).agg(
        floor_slope=("floor_slope", "median"), dips=("dips", "sum"), spikes=("spikes", "sum"),
        resid_robust_sd=("resid_robust_sd", "median"), mean_c=("mean_c", "median"),
        median_abs_err_vs_tracker=("median_abs_err_vs_tracker", "median"))
    text = (f"# Shadow-free registration, full time series ({df['lane'].nunique()} lanes, "
            f"{(~df['stationary'].astype(bool)).sum()} moving samples)\n\n"
            f"Pooled (median across lanes; dips/spikes summed):\n\n{pooled.round(3).to_string()}\n\n"
            f"Per lane:\n\n{m.round(3).to_string(index=False)}\n")
    (OUT / "full_timeseries_summary.md").write_text(text)
    print(text)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    x = np.arange(len(VARIANTS))
    cols = [COLORS[v] for v in VARIANTS]
    labels = list(VARIANTS.values())
    axes[0].bar(x, pooled["floor_slope"], color=cols, width=0.65)
    axes[0].set_title("Floor coupling (moving)\nmedian slope across lanes, °C/°C", fontsize=10)
    axes[1].bar(x, pooled["resid_robust_sd"], color=cols, width=0.65)
    axes[1].set_title("Moving-sample jitter\nmedian robust SD of residual, °C", fontsize=10)
    w = 0.36
    axes[2].bar(x - w / 2, pooled["dips"], w, color=cols, label="dips")
    axes[2].bar(x + w / 2, pooled["spikes"], w, color=cols, hatch="///", edgecolor="white", label="spikes")
    axes[2].set_title(f"Moving dips / spikes (|resid| > {THRESH_C} °C)\ncount, all lanes", fontsize=10)
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xticks(x, labels, rotation=20, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_shadowfree_full_metrics.{ext}", dpi=150)
    plt.close(fig)

    # Example timecourse: lane with the most production dips, +/-60 s around its largest one.
    lane = m[m.variant == "production"].sort_values("dips").iloc[-1]["lane"]
    g = df[(df.lane == lane) & ~df["stationary"].astype(bool)]
    res = rolling_residual(g["thermal_t"].values, g["t_prod"].values)
    t0 = g["thermal_t"].values[np.argmin(res)]
    g = df[(df.lane == lane) & df["thermal_t"].between(t0 - 60, t0 + 60)]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(g["thermal_t"], g["t_ring"], color="#bbbbbb", lw=2, label="local floor ring")
    ax.plot(g["thermal_t"], g["mouse_surface_temp_mean"], color="#e07b00", lw=1.5, label="thermal tracker ROI")
    for v in ["t_prod", "t_excl_rereg"]:
        ax.plot(g["thermal_t"], g[v], color=COLORS[v], lw=2, marker="o", ms=3, label=VARIANTS[v])
    ax.set_title(f"{lane}: ±60 s around the largest production dip", fontsize=10)
    ax.set_xlabel("thermal time (s)")
    ax.set_ylabel("°C")
    ax.legend(frameon=False, fontsize=8, ncol=4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_shadowfree_example_timecourse.{ext}", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
