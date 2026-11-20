# Sanity-check the thermal-tracking inputs, the Craniotomy/Nestlet joins, and that the lanes, mice
# and bouts match the RGB+thermal analysis of the same data version. Run from r_analysis/.
source("R/data.R")

frames <- load_frames()
cat("\nThermal tracking frames (qc_flag == 'ok', from entry; craniotomy joined):\n")
cat(sprintf("  %d rows, %d lanes, STATIONARY_BOUTS_ONLY = %s\n", nrow(frames),
            nrow(distinct(frames, session, track)), STATIONARY_BOUTS_ONLY))
cat("  craniotomy values:\n");        print(table(frames$craniotomy, useNA = "ifany"))
cat("  virus x injection counts:\n"); print(table(frames$virus, frames$injection, useNA = "ifany"))
cat("  stationary counts:\n");        print(table(frames$stationary, useNA = "ifany"))
cat(sprintf("  clipped mouse ROI (v3 fallback): %d frames\n", sum(frames$mouse_roi_clipped, na.rm = TRUE)))
for (outcome in c("mouse_surface_temp_mean_c", "mouse_floor_delta_c", "velocity_smooth_px_s")) {
  cat(sprintf("    %-28s applicable=%d\n", outcome, nrow(filter_for_outcome(frames, outcome))))
}
d <- frames$mouse_floor_delta_c - (frames$mouse_surface_temp_mean_c - frames$tracking_floor_temp_c)
stopifnot(max(abs(d), na.rm = TRUE) < 1e-3)  # tracker delta == surface - floor (CSV rounds to 1e-4)

bouts <- load_bouts()
cat(sprintf("\nThermal bout table: %d bouts, %d lanes\n", nrow(bouts), nrow(distinct(bouts, session, track))))

# Same data version on the RGB+thermal side: same lanes, mouse IDs and bouts?
rgb_dir <- c("retrack_2026-10" = "../landmark_outputs",
             "retrack_v2_2026-10" = "../thermalFeatures/retrack_v2_2026-10/landmark_join",
             "retrack_v3_2026-10" = "../thermalFeatures/retrack_v3_2026-10/landmark_join")[[DATA_VERSION]]
rgb_bouts <- file.path(rgb_dir, "master_landmarks_with_metadata_bout.csv")
if (file.exists(rgb_bouts) && !is.finite(ANALYSIS_WINDOW_SEC)) {
  rb <- read_csv(rgb_bouts, show_col_types = FALSE,
                 col_select = c("session", "track", "mouse_id", "bout_start_thermal_sec", "bout_end_thermal_sec")) |>
    mutate(mouse_id = as.character(mouse_id))
  tb <- bouts |> select(session, track, mouse_id, bout_start_thermal_sec, bout_end_thermal_sec)
  keys <- c("session", "track", "bout_start_thermal_sec", "bout_end_thermal_sec")
  cat(sprintf("  vs RGB+thermal bouts: %d here, %d there, %d only here, %d only there\n",
              nrow(tb), nrow(rb), nrow(anti_join(tb, rb, by = keys)), nrow(anti_join(rb, tb, by = keys))))
  ids <- inner_join(distinct(tb, session, track, mouse_id), distinct(rb, session, track, mouse_id),
                    by = c("session", "track"), suffix = c("_thermal", "_rgb"))
  cat(sprintf("  lane mouse IDs disagreeing: %d of %d lanes\n",
              sum(ids$mouse_id_thermal != ids$mouse_id_rgb), nrow(ids)))
}

cat("\nOK: inputs loaded; Craniotomy/Nestlet joins have full coverage (they stop on any unmatched row).\n")
