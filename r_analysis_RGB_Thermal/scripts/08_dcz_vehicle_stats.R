# DCZ vs Vehicle mixed models (lmer) behind the spaghetti and all_experiments figures.
# Run from r_analysis_RGB_Thermal/. Writes output/<DATA_VERSION>/statistics/{spaghetti_stats,
# all_experiments_stats}/ (windowed: statistics/<window>s_post_entry_stats/...). See R/stats_dcz_vehicle.R.
source("R/data.R")
source("R/dcz_vehicle_units.R")
source("R/tracking_activity.R")
source("R/stats_dcz_vehicle.R")

frames <- load_frames()
bouts <- load_bouts()
activity <- load_activity(frames)

res <- build_dcz_vehicle_stats(frames, bouts, activity$lanes)

cat("\nDCZ - Vehicle (injection_typeDCZ), full dataset:\n")
print(as.data.frame(res |>
  filter(term == "injection_typeDCZ", tier == "full_dataset") |>
  select(unit, virus, outcome, model, n_obs, estimate, conf.low, conf.high, p.value, singular)), digits = 3)
cat("\nDone. Tables written to", stats_root(), "\n")
