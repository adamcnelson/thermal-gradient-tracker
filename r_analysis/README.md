# r_analysis — R/ggplot2 analysis of the thermal-tracking measurements

The thermal-only counterpart of `../r_analysis_RGB_Thermal/`. It produces the same figures, with
the same layouts and file names, and the same statistics, organized in the same folders. The
difference is the temperature source: the thermal tracker's own per-frame mouse and floor ROIs
(`master_tracking_with_metadata.csv`, `bout_table.csv`) instead of the RGB→thermal homography
(Stage 7 landmark masters). The paper reports both. Run the same `DATA_VERSION` on both sides to
compare them on identical sessions, lanes, mice and bouts.

The original thermal-tracking analysis (project_brief_v6, `mouse_surface_temp_mean` only, its own
figure set) is kept unchanged in `../r_analysis_originalArchive/`.

## What it reads

One **data version** at a time (`R/data_versions.R`, `DATA_VERSION` env var; default
`retrack_v3_2026-10`). These are the same SLURM runs as in `../r_analysis_RGB_Thermal/R/data_versions.R`:

| Input | Used for |
|---|---|
| `thermalFeatures/<run>/retrack/master_tracking_with_metadata.csv` | frame table (qc_flag == "ok", ~1 Hz), velocity, distance |
| `thermalFeatures/<run>/retrack/bout_table.csv` | rest bouts (the same 1682 bouts Stage 7 measured in v3) |
| Stage 7 session configs | **arena-entry times only**, so every lane starts at the same moment as in the RGB analysis |
| `../metadata/LUT_CLEAN_July6.csv` | Craniotomy and Nestlet joins |

`R/data.R::load_frames()` / `load_bouts()` reshape the tracker tables into the landmark masters'
column names, so every `R/plot_*.R`, `R/model_timeseries.R` and `R/stats_dcz_vehicle.R` here is a
copy of the RGB_Thermal file with only the outcome lists and labels changed:

| Column used by the shared code | Thermal-tracking source |
|---|---|
| `mouse_surface_temp_mean_c` (frame) | `mouse_surface_temp_mean`: mean of the tracker's mouse ROI (circle on the thermal blob) |
| `mouse_floor_delta_c` (frame) | `mouse_minus_floor_temp_mean` |
| `tracking_floor_temp_c` (frame) | `floor_temp_mean`, identical to the RGB analysis |
| `velocity_smooth_px_s`, `stationary` | identical to the RGB analysis |
| `dorsal_mean_c`, `mean_floor_temp_c` (bout) | `mouse_surface_temp_mean_bout`, `floor_temp_mean_bout` |

## Differences from `r_analysis_RGB_Thermal`

- **Outcomes**: mouse surface temperature, mouse − floor ΔT, velocity, floor preference
  (stationary and moving), distance, and bout organization. **Warm-spot temperature and tail ΔT
  are absent**: they need RGB landmarks (posture, tail), so those figures and models don't exist here.
- **File names are kept identical**, including `*_dorsal_all_states.png`, so the two output trees
  match file for file and the Illustrator layouts can be relinked by swapping the folder. In these
  figures the y label reads "Mouse surface temperature, thermal ROI", not "Dorsal".
- **Sampling**: every valid tracking frame (1 Hz) instead of Stage 7's samples (every ~13 s in
  bouts, 1 Hz while moving). `STATIONARY_BOUTS_ONLY = TRUE` (`R/data.R`) keeps Stage 7's state
  definition: "Stationary" = frames inside a rest bout. Stationary stretches too short to be a
  bout are dropped, as Stage 7 drops them. Set it to FALSE to keep every stationary frame
  (the original r_analysis convention). Whole-session ("all states") values use the same time
  weighting as the RGB side (`dcz_vehicle_units.R`).
- **Window coverage** (`ANALYSIS_WINDOW_SEC`): a lane counts as covering the window by its thermal
  recording, not its RGB video, so lanes with short RGB video can stay in here but drop out on the
  RGB side.
- **No per-sample registration QC**: the tracker ROI has no RGB→thermal registration step. Its QC
  is the tracker's `qc_flag` (blob found, no jump, blob warmer than the floor). In v3, edge-resting
  frames with a clipped ROI are kept (`mouse_roi_clipped`, 2,969 frames).

Everything else (craniotomy contrasts, nestlet tiers, 1750 s window, LMM/GAMM models, `lmer`
statistics, activity from tracking, INPUTS.sha256 guard) is the same code. See the design notes
in `../r_analysis_RGB_Thermal/README.md`.

## How to run

From `r_analysis/` (this directory):

```r
renv::restore()   # first time only (renv.lock is the RGB_Thermal one)
```

Then run the whole analysis:

```bash
DATA_VERSION=retrack_v3_2026-10 scripts/run_all.sh
```

This writes whole sessions to `output/<version>/` and entry + 1750 s to
`output/<version>/1750s_post_entry/`. You can also run scripts individually; set `DATA_VERSION`
first, and `ANALYSIS_WINDOW_SEC` for the windowed run. Every figure is written as `.png` and vector `.pdf`
(`R/save_plot.R`, same as RGB_Thermal). `scripts/00_sanity_check.R` additionally
checks that lanes, mouse IDs and bouts match the RGB+thermal masters of the same data version.

| Script | Produces (under `output/<version>/`) |
|---|---|
| `00_sanity_check.R` | schema, joins, and the lane/mouse/bout cross-check against the RGB side; no figures |
| `01_timecourse_plots.R` | `timecourse/`: surface temp, mouse − floor ΔT, floor and activity time courses per virus |
| `02_spaghetti_paired_reproduce.R` | `spaghetti/{full_dataset,with_nestlet,no_nestlet}/`: per-mouse DCZ vs Vehicle |
| `03_craniotomy_plots.R` | `craniotomy/`: Pre/Saline vs Post/Vehicle and vs Post/Saline (confounded with time) |
| `04_distribution_plots.R` | `distributions/`: rest / non-rest histograms per virus, velocity all states |
| `05_bout_organization_plots.R` | `bout_organization/`: bouts per session, bout duration |
| `06_timeseries_models.R` | `models/`: LMM + GAMM per outcome × virus, activity LMM |
| `07_all_experiments_plots.R` | `all_experiments/`: one dot per session × lane |
| `08_dcz_vehicle_stats.R` | `statistics/{spaghetti_stats,all_experiments_stats}/`: `lmer` per virus × tier × outcome |

Interactive use in RStudio: `RSTUDIO_GUIDE.md`.
