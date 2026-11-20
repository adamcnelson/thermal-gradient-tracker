# Which SLURM results the analysis reads, and where its figures go.
#
# Thermal-tracking analysis: the same data versions as ../r_analysis_RGB_Thermal/R/data_versions.R
# (same SLURM runs, same names), but the temperature outcomes come from the thermal tracker's own
# per-frame table and bout table instead of the Stage 7 landmark masters. Use the same
# DATA_VERSION on both sides to compare the two measurements on identical sessions and bouts.
#
# Each data version names every input file explicitly; DATA_VERSION (env var) picks one, and all
# output goes to output/<DATA_VERSION>/ (+ <window>s_post_entry/), so results from different
# SLURM runs never overwrite each other. scripts/run_all.sh records the inputs' sha256 in
# output/<DATA_VERSION>/INPUTS.sha256 and refuses to rerun into a folder whose inputs changed.
#
#   tracking_csvs   master_tracking_with_metadata.csv per tracking run (frame level, ~1 Hz)
#   bout_csvs       the bout_table.csv written next to each of them (same order)
#   stage7_configs  only for the human-verified arena-entry times (identical analysis windows
#                   to the RGB+thermal analysis); no Stage 7 measurement is read
# A lane present in several tracking runs is taken from the last. Paths are relative to r_analysis/.

DATA_VERSIONS <- list(
  "retrack_2026-10" = list(
    tracking_csvs = c(
      "../thermalFeatures/retrack_2026-10/retrack/master_tracking_with_metadata.csv",
      "../thermalFeatures/recover_2026-10/retrack/retrack/master_tracking_with_metadata.csv",
      "../thermalFeatures/recover_lanes_2026-10/retrack/retrack/master_tracking_with_metadata.csv"),
    bout_csvs = c(
      "../thermalFeatures/retrack_2026-10/retrack/bout_table.csv",
      "../thermalFeatures/recover_2026-10/retrack/retrack/bout_table.csv",
      "../thermalFeatures/recover_lanes_2026-10/retrack/retrack/bout_table.csv"),
    stage7_configs = c(
      "../stage7_sessions_config.json",
      "../thermalFeatures/stage7_inherited/stage7_sessions_config_inherited.json",
      "../thermalFeatures/recover_2026-10/stage7/stage7_sessions_config_recover.json",
      "../thermalFeatures/recover_lanes_2026-10/stage7/stage7_sessions_config_recover_lanes.json")
  ),
  "retrack_v2_2026-10" = list(
    tracking_csvs = "../thermalFeatures/retrack_v2_2026-10/retrack/master_tracking_with_metadata.csv",
    bout_csvs = "../thermalFeatures/retrack_v2_2026-10/retrack/bout_table.csv",
    stage7_configs = "../thermalFeatures/retrack_v2_2026-10/stage7/stage7_sessions_config_v2.json"
  ),
  "retrack_v3_2026-10" = list(
    tracking_csvs = "../thermalFeatures/retrack_v3_2026-10/retrack/master_tracking_with_metadata.csv",
    bout_csvs = "../thermalFeatures/retrack_v3_2026-10/retrack/bout_table.csv",
    stage7_configs = "../thermalFeatures/retrack_v3_2026-10/stage7/stage7_sessions_config_retrack_v3_2026-10.json"
  )
)

DATA_VERSION <- Sys.getenv("DATA_VERSION", "retrack_v3_2026-10")
if (!DATA_VERSION %in% names(DATA_VERSIONS)) {
  stop("Unknown DATA_VERSION '", DATA_VERSION, "'; known: ", paste(names(DATA_VERSIONS), collapse = ", "))
}
DATA_INPUTS <- DATA_VERSIONS[[DATA_VERSION]]
LUT_CSV <- file.path("..", "metadata", "LUT_CLEAN_July6.csv")

# Every file this version reads, for the INPUTS.sha256 manifest.
data_version_files <- function(inputs = DATA_INPUTS) {
  c(inputs$tracking_csvs, inputs$bout_csvs, inputs$stage7_configs, LUT_CSV)
}
