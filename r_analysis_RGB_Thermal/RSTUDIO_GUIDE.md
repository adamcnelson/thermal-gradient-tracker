# Working with this folder in RStudio

## What's what

| Item | What it is | Do you open it? |
|---|---|---|
| `renv.lock` | A list of every package + exact version this project uses (JSON). | No. `renv` reads it. Never edit by hand. |
| `renv/` | The project's private package library + the `activate.R` bootstrap. | No. |
| `.Rprofile` | One line, `source("renv/activate.R")`. Runs automatically when R starts in this folder, so `library()` uses the project's packages, not your global ones. | No. |
| `R/` | **Function definitions only** (loading data, plotting, models). Sourcing a file defines functions; nothing is computed or saved. | Yes, to read or change *how* something is done. |
| `scripts/` | **The things you run**, numbered `00`–`08`. Each loads data, calls functions from `R/`, writes to `output/`. | Yes, this is where to start. |
| `output/<DATA_VERSION>/` | Figures/tables, one folder per SLURM data version. Not in git. | Look at results. |

## 1. Open it as an RStudio project (once)

File → New Project → **Existing Directory** → pick `r_analysis_RGB_Thermal/` → Create Project.
This makes `r_analysis_RGB_Thermal.Rproj`. From now on, open that file (double-click it, or File → Open Project).

Why: every path in the code is relative to this folder (`"R/data.R"`, `"../metadata/…"`). Opening the
project sets the working directory here and starts renv. Check with `getwd()`.

The first time, or if you see "package not installed / broken symlinks", run in the Console:

```r
renv::restore()   # install the locked package versions
renv::repair()    # only if packages are reported as broken symlinks
```

## 2. Pick the data version BEFORE sourcing anything

`R/data.R` reads two environment variables **at the moment it's sourced**:

```r
Sys.setenv(DATA_VERSION = "retrack_v3_2026-10")   # which SLURM results (see R/data_versions.R)
Sys.setenv(ANALYSIS_WINDOW_SEC = "Inf")           # whole sessions; "1750" = entry + 1750 s
```

To switch versions/windows later: Session → Restart R, set them again, then re-source.

## 3. Step through a script line by line

Open e.g. `scripts/02_spaghetti_paired_reproduce.R` and put the cursor on the first line. **Cmd+Enter** runs
the current line (or selection) and moves down. Cmd+Shift+Enter runs the whole file.

```r
source("R/data.R")              # defines load_frames(), load_bouts(), filter_for_outcome(), ...
source("R/dcz_vehicle_units.R") # DCZ/Vehicle subset, per-session means, labels
source("R/tracking_activity.R")
source("R/plot_spaghetti.R")

frames <- load_frames()         # ~1 row per Stage 7 sample   -> View(frames), names(frames)
bouts  <- load_bouts()          # 1 row per stationary bout
activity <- load_activity(frames)
```

Now everything is in the Environment pane. Instead of the `build_…()` call at the end (which writes ~60
files), make **one** figure and look at it:

```r
colors <- mouse_colors(dcz_vehicle_subset(frames))
p <- plot_dcz_vehicle_paired_one(frames, "mouse_surface_temp_mean_c", "Gq", "full_dataset", colors)
p                                                     # shows in the Plots pane
ggsave("~/Desktop/test.png", p, width = 8, height = 5)  # save it somewhere other than output/
```

## 4. Look inside a function

- Cursor on a function name → **F2** (or Cmd+click) jumps to its definition in `R/`.
- `debugonce(plot_dcz_vehicle_paired_one)` and then call it: RStudio stops at its first line. Step with
  **F10**, inspect variables in the Console, and leave with `Q`.
- Or copy the function body into the Console and run it line by line, after setting its arguments
  yourself (`outcome <- "warm_spot_temp_c"; virus_name <- "Gq"; ...`).

## 5. Statistics interactively

```r
source("R/stats_dcz_vehicle.R")
exp <- stats_data_experiments(frames, bouts, activity$lanes)   # the all_experiments dots
d <- exp |> dplyr::filter(virus == "Gq", outcome == "floor_preference")
fit_outcome_models(d)                                          # the 3 models written to CSV

# or your own model, same coding as the CSVs:
d2 <- d |> dplyr::mutate(injection_type = factor(injection, c("Vehicle", "DCZ")),
                         stationary_type = factor(state, c("Stationary", "Non-stationary")))
m <- lmerTest::lmer(value ~ injection_type * stationary_type + (1 | mouse_id), data = d2)
summary(m)
```

You can also skip the pipeline: every stats folder has `lmer_input_data.csv` holding the exact
rows fitted. `readr::read_csv()` it and model away.

## 6. Editing the code

- To change **how** a figure or model works, edit the function in `R/…`. Then re-`source()` that file (or click
  **Source** at the top of the editor) and re-run your call. No need to restart.
- Common knobs: outcome labels `DCZ_VEHICLE_OUTCOME_LABELS` (`R/dcz_vehicle_units.R`); which outcomes
  get an all-states figure `ALL_STATES_OUTCOMES`; timecourse bins `TIMECOURSE_BIN_WIDTH_SEC`
  (`R/plot_timecourse.R`); model formulas `F_BOTH` / `F_INJ` (`R/stats_dcz_vehicle.R`); Vehicle/DCZ order
  (`.X_LEVELS` in `R/plot_all_experiments.R`, the `levels =` in `R/plot_spaghetti.R`).
- To regenerate everything: run this from RStudio's **Terminal** tab (not the Console):
  `DATA_VERSION=retrack_v3_2026-10 scripts/run_all.sh`. It runs scripts 01–08 for whole sessions and
  for the 1750 s window. If the inputs changed since that folder was made, it refuses to run. Add a
  new data version instead of overwriting.
- `git diff` (or RStudio's Git pane, if enabled) shows exactly what you changed.
