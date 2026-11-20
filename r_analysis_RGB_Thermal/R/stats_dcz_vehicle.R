library(dplyr)
library(lme4)
library(lmerTest)

# DCZ vs Vehicle mixed models behind the spaghetti and all_experiments figures, per virus x
# nestlet tier x outcome. Needs R/data.R, R/dcz_vehicle_units.R and R/tracking_activity.R sourced.
#
# Models (lmerTest::lmer, REML; Vehicle and Stationary are the reference levels, so the
# injection_typeDCZ row is DCZ - Vehicle):
#   outcomes measured per state   value ~ injection_type + stationary_type + (1 | mouse_id)   both states
#                                 value ~ injection_type + (1 | mouse_id)                     stationary only
#                                 value ~ injection_type + (1 | mouse_id)                     non-stationary only
#   whole-session outcomes        value ~ injection_type + (1 | mouse_id)
#
# Unit of analysis = what the figure draws:
#   spaghetti_stats        one value per mouse x injection (x state) -- the spaghetti points
#   all_experiments_stats  one value per experiment (session x lane) x state -- the dots
# With 4 mice per virus the mouse-level models have 8 (16) rows, so expect singular fits
# (mouse variance estimated at 0); the `singular` column flags them.

STATS_UNITS <- c(spaghetti = "spaghetti_stats", all_experiments = "all_experiments_stats")

# output/<version>/statistics/ (whole sessions) or .../statistics/<window>s_post_entry_stats/.
stats_root <- function() {
  base <- file.path(Sys.getenv("OUTPUT_ROOT", file.path("output", DATA_VERSION)), "statistics")
  if (is.finite(ANALYSIS_WINDOW_SEC)) file.path(base, sprintf("%gs_post_entry_stats", ANALYSIS_WINDOW_SEC)) else base
}

# ── Data: one long table per unit, columns outcome, virus, mouse_id, injection, nestlet,
#    state (NA for whole-session outcomes), value ────────────────────────────────────────────

.with_outcome <- function(df, name) df |> mutate(outcome = name, state = as.character(state))

# Per experiment (session x lane), exactly the all_experiments dots.
stats_data_experiments <- function(frames_df, bouts_df, activity_lanes) {
  keep <- c("outcome", "virus", "mouse_id", "injection", "nestlet", "session", "track", "state", "value")
  parts <- list(
    experiment_means_floor(bouts_df) |> mutate(state = "Stationary") |> .with_outcome("floor_preference"),
    experiment_medians_floor_moving(frames_df) |> mutate(state = "Non-stationary") |> .with_outcome("floor_preference")
  )
  for (o in names(DCZ_VEHICLE_OUTCOME_LABELS)) {
    parts[[length(parts) + 1]] <- experiment_means_frame(frames_df, o) |> .with_outcome(o)
  }
  for (o in names(ALL_STATES_OUTCOMES)) {
    parts[[length(parts) + 1]] <- experiment_means_all_states(frames_df, bouts_df, o) |>
      mutate(state = NA) |> .with_outcome(paste0(ALL_STATES_OUTCOMES[[o]], "_all_states"))
  }
  for (col in names(ACTIVITY_OUTCOMES)) {
    parts[[length(parts) + 1]] <- dcz_vehicle_subset(activity_lanes) |>
      mutate(value = .data[[col]], state = NA) |> .with_outcome(ACTIVITY_OUTCOMES[[col]]$file)
  }
  bind_rows(lapply(parts, function(d) select(d, any_of(keep))))
}

# Per mouse, exactly the spaghetti points: frame outcomes pool the mouse's samples and floor
# preference (stationary) its bouts, as plot_spaghetti.R does; everything else is the mean of
# the mouse's session values.
stats_data_mice <- function(frames_df, bouts_df, experiments, tier) {
  pooled_frames <- lapply(names(DCZ_VEHICLE_OUTCOME_LABELS), function(o) {
    dcz_vehicle_subset(frames_df) |>
      filter_nestlet_tier(tier) |>
      filter_for_outcome(o) |>
      mutate(state = ifelse(stationary, "Stationary", "Non-stationary")) |>
      group_by(virus, mouse_id, injection, state) |>
      summarise(value = mean(.data[[o]]), .groups = "drop") |>
      mutate(outcome = o)
  })
  pooled_bouts <- dcz_vehicle_subset(bouts_df) |>
    filter_nestlet_tier(tier) |>
    filter(!is.na(mean_floor_temp_c)) |>
    group_by(virus, mouse_id, injection) |>
    summarise(value = mean(mean_floor_temp_c), .groups = "drop") |>
    mutate(state = "Stationary", outcome = "floor_preference")
  from_sessions <- experiments |>
    filter_nestlet_tier(tier) |>
    filter(!(outcome %in% names(DCZ_VEHICLE_OUTCOME_LABELS)),
           !(outcome == "floor_preference" & state == "Stationary")) |>
    group_by(outcome, virus, mouse_id, injection, state) |>
    summarise(value = mean(value), .groups = "drop")
  bind_rows(pooled_frames, pooled_bouts, from_sessions)
}

# ── Models ──────────────────────────────────────────────────────────────────────────────────

.fit_one <- function(d, formula, model_name) {
  d <- d |> mutate(injection_type = factor(injection, levels = c("Vehicle", "DCZ")),
                   stationary_type = factor(state, levels = c("Stationary", "Non-stationary")),
                   mouse_id = factor(mouse_id))
  base <- tibble(model = model_name, formula = deparse(formula), n_obs = nrow(d),
                 n_mice = n_distinct(d$mouse_id),
                 n_vehicle = sum(d$injection_type == "Vehicle"), n_dcz = sum(d$injection_type == "DCZ"))
  if (n_distinct(d$injection_type) < 2 || n_distinct(d$mouse_id) < 2 || nrow(d) <= 3) {
    return(mutate(base, term = "not fitted", note = "too little data"))
  }
  warn <- character(0)
  fit <- withCallingHandlers(
    tryCatch(lmerTest::lmer(formula, data = d, REML = TRUE), error = function(e) e),
    warning = function(w) { warn <<- c(warn, conditionMessage(w)); invokeRestart("muffleWarning") })
  if (inherits(fit, "error")) return(mutate(base, term = "fit failed", note = conditionMessage(fit)))
  vc <- as.data.frame(VarCorr(fit))
  fe <- broom.mixed::tidy(fit, effects = "fixed", conf.int = TRUE)
  bind_cols(base[rep(1, nrow(fe)), ], fe |> select(-any_of("effect"))) |>
    mutate(mouse_sd = vc$sdcor[vc$grp == "mouse_id"], residual_sd = vc$sdcor[vc$grp == "Residual"],
           singular = isSingular(fit), note = paste(unique(warn), collapse = "; "))
}

F_BOTH <- value ~ injection_type + stationary_type + (1 | mouse_id)
F_INJ <- value ~ injection_type + (1 | mouse_id)

# All models for one outcome's rows (one virus, one tier).
fit_outcome_models <- function(d) {
  if (all(is.na(d$state))) return(.fit_one(d, F_INJ, "whole session"))
  states <- unique(d$state)
  out <- list()
  if (length(states) == 2) out$both <- .fit_one(d, F_BOTH, "both states")
  for (s in c("Stationary", "Non-stationary")) {
    if (s %in% states) out[[s]] <- .fit_one(filter(d, state == s), F_INJ, paste(tolower(s), "only"))
  }
  bind_rows(out)
}

# Writes <stats_root>/<unit>_stats/{<tier>/lmer_<virus>_<outcome>.csv, lmer_all_results.csv,
# lmer_injection_effects.csv, lmer_input_data.csv}; returns the stacked results.
build_dcz_vehicle_stats <- function(frames_df, bouts_df, activity_lanes) {
  experiments <- stats_data_experiments(frames_df, bouts_df, activity_lanes)
  all_res <- list()
  for (unit in names(STATS_UNITS)) {
    unit_dir <- file.path(stats_root(), STATS_UNITS[[unit]])
    inputs <- list(); results <- list()
    for (tier in names(NESTLET_TIERS)) {
      dir.create(file.path(unit_dir, tier), recursive = TRUE, showWarnings = FALSE)
      data <- if (unit == "spaghetti") {
        stats_data_mice(frames_df, bouts_df, experiments, tier)
      } else {
        filter_nestlet_tier(experiments, tier)
      }
      inputs[[tier]] <- mutate(data, tier = tier, .before = 1)
      for (virus_name in c("Gi", "Gq")) for (o in unique(data$outcome)) {
        res <- fit_outcome_models(filter(data, virus == virus_name, outcome == o)) |>
          mutate(unit = unit, tier = tier, virus = virus_name, outcome = o, .before = 1)
        readr::write_csv(res, file.path(unit_dir, tier, sprintf("lmer_%s_%s.csv", virus_name, o)))
        results[[length(results) + 1]] <- res
      }
    }
    res <- bind_rows(results)
    readr::write_csv(res, file.path(unit_dir, "lmer_all_results.csv"))
    readr::write_csv(filter(res, term == "injection_typeDCZ"), file.path(unit_dir, "lmer_injection_effects.csv"))
    readr::write_csv(bind_rows(inputs), file.path(unit_dir, "lmer_input_data.csv"))
    all_res[[unit]] <- res
  }
  bind_rows(all_res)
}
