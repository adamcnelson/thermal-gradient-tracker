library(dplyr)
library(ggplot2)

# Section 4.1 — time-course plots (frame-level for the 3 feature outcomes;
# bout-level for the floor-preference outcome, which has no frame-level
# equivalent -- see data.R's OUTCOME_COLS note on why floor_temp_mean_c
# can't stand in for mean_floor_temp_c).
#
# Craniotomy split deliberately OMITTED for now (Adam, 2026-09-02): every
# session in the current 6-session corpus is craniotomy=="Post" -- there is
# no pre-craniotomy data to split against, so a pre/post facet would just
# produce empty "pre" figures. Revisit once pre-craniotomy sessions exist
# in the pipeline; filter_for_outcome()/join_craniotomy() already carry
# `craniotomy` through so adding the split back is a small change, not a
# redesign.
#
# Time alignment: same binning approach as r_analysis/R/plot_timecourse.R
# (open question D there) -- bin elapsed_time_thermal_sec into bin_width-
# second intervals, take each mouse's per-bin mean first, then average
# those per-mouse bin means across mice per injection, so a mouse with more
# samples in a bin doesn't dominate. SEM is 0 when only one mouse
# contributes. Velocity and distance come from the tracking instead (plot_activity_timecourse()).
TIMECOURSE_BIN_WIDTH_SEC <- 30

.sem <- function(x) {
  x <- x[!is.na(x)]
  if (length(x) <= 1) return(0)
  sd(x) / sqrt(length(x))
}

.n_mice_label <- function(df) {
  n <- df |> distinct(injection, mouse_id) |> count(injection, name = "n_mice")
  paste(sprintf("%s: n=%d %s", n$injection, n$n_mice, ifelse(n$n_mice == 1, "mouse", "mice")), collapse = ", ")
}

.outcome_labels <- c(
  mouse_surface_temp_mean_c = "Dorsal surface temp (°C)",
  warm_spot_temp_c = "Warm-spot temp (°C)",
  tail_delta_t_c = "Tail ΔT (°C)",
  mouse_floor_delta_c = "Mouse − floor ΔT (°C)",
  # Only drawn per state (TIMECOURSE_STATE_SPLITS): the floor temp under the mouse, per frame --
  # the signal the bout-level floor preference averages, but also defined while moving.
  tracking_floor_temp_c = "Floor temp under mouse (°C)"
)

# Outcomes also drawn as one figure per stationary state (*_<virus>_stationary.png /
# *_<virus>_nonstationary.png), next to the all-samples figure. tracking_floor_temp_c has no
# all-samples figure: the bout-level floor preference plot is its whole-experiment counterpart.
TIMECOURSE_STATE_SPLITS <- c("mouse_surface_temp_mean_c", "mouse_floor_delta_c", "tracking_floor_temp_c")
TIMECOURSE_ALL_SAMPLES <- c("mouse_surface_temp_mean_c", "warm_spot_temp_c", "tail_delta_t_c", "mouse_floor_delta_c")
.TC_STATES <- c(stationary = TRUE, nonstationary = FALSE)

# One figure: per-mouse thin traces + group mean +/- SEM ribbon, colored by
# injection, for a single (virus, outcome) combination. Restricted to
# injection %in% c("DCZ", "Vehicle") -- matches r_analysis/'s post-craniotomy
# convention; since this corpus is all-Post already, that's the only
# meaningful restriction available (excludes Saline/rehabituation, none of
# which are present here anyway).
# stationary = NULL: all samples; TRUE / FALSE: that state's samples only.
plot_timecourse_one <- function(frames_df, virus_val, outcome, stationary = NULL,
                                bin_width = TIMECOURSE_BIN_WIDTH_SEC) {
  df <- frames_df |>
    filter(virus == virus_val, injection %in% c("DCZ", "Vehicle"))
  df <- if (outcome %in% OUTCOME_COLS) filter_for_outcome(df, outcome) else filter(df, !is.na(.data[[outcome]]))
  if (!is.null(stationary)) df <- df |> filter(.data$stationary == .env$stationary)
  df <- df |>
    mutate(
      time_bin = floor(elapsed_time_thermal_sec / bin_width) * bin_width,
      mouse_id = as.character(mouse_id)
    )

  if (nrow(df) == 0) return(NULL)

  n_mice_label <- .n_mice_label(df)

  mouse_traces <- df |>
    group_by(mouse_id, injection, time_bin) |>
    summarise(value = mean(.data[[outcome]], na.rm = TRUE), .groups = "drop")

  group_trace <- mouse_traces |>
    group_by(injection, time_bin) |>
    summarise(
      mean_value = mean(value, na.rm = TRUE),
      sem_value = .sem(value),
      .groups = "drop"
    ) |>
    mutate(ymin = mean_value - sem_value, ymax = mean_value + sem_value)

  ylabel <- .outcome_labels[[outcome]]
  if (is.null(ylabel)) ylabel <- outcome
  state_label <- if (is.null(stationary)) "all samples" else if (stationary) "stationary samples only" else "non-stationary samples only"

  ggplot() +
    geom_line(
      data = mouse_traces,
      aes(x = time_bin, y = value, color = injection, group = interaction(mouse_id, injection)),
      linewidth = 0.3, alpha = 0.25
    ) +
    geom_ribbon(
      data = group_trace,
      aes(x = time_bin, ymin = ymin, ymax = ymax, fill = injection),
      alpha = 0.2, color = NA
    ) +
    geom_line(
      data = group_trace,
      aes(x = time_bin, y = mean_value, color = injection),
      linewidth = 1.1
    ) +
    labs(
      title = sprintf("%s — %s — %s", ylabel, virus_val, state_label),
      subtitle = sprintf(
        "Per-mouse traces (thin) + group mean ± SEM (%ds bins); post-craniotomy only\n%s",
        bin_width, n_mice_label
      ),
      x = "Elapsed time (thermal clock, s)", y = ylabel, color = "Injection", fill = "Injection",
      caption = window_caption()
    ) +
    theme_minimal()
}

# Floor-preference time-course: bout-level (mean_floor_temp_c), binned like the frame-level
# outcomes -- per-mouse mean per bin, then group mean +/- SEM across mice. (The original unbinned
# one-point-per-bout version only read sensibly with 1 mouse per cell; with 4 mice x 3-4 sessions
# the bouts of different mice/sessions zigzag into one line.) Wider bins than the frame-level
# plots: ~30 bouts per mouse per condition over a ~35 min session.
FLOOR_TIMECOURSE_BIN_WIDTH_SEC <- 300

plot_floor_preference_timecourse <- function(bouts_df, virus_val, bin_width = FLOOR_TIMECOURSE_BIN_WIDTH_SEC) {
  df <- bouts_df |>
    filter(virus == virus_val, injection %in% c("DCZ", "Vehicle"), !is.na(mean_floor_temp_c)) |>
    mutate(
      mouse_id = as.character(mouse_id),
      time_bin = floor(bout_start_thermal_sec / bin_width) * bin_width + bin_width / 2
    )

  if (nrow(df) == 0) return(NULL)

  mouse_traces <- df |>
    group_by(mouse_id, injection, time_bin) |>
    summarise(value = mean(mean_floor_temp_c, na.rm = TRUE), .groups = "drop")

  group_trace <- mouse_traces |>
    group_by(injection, time_bin) |>
    summarise(mean_value = mean(value, na.rm = TRUE), sem_value = .sem(value), n = n(), .groups = "drop") |>
    mutate(ymin = mean_value - sem_value, ymax = mean_value + sem_value)

  ggplot() +
    geom_line(
      data = mouse_traces,
      aes(x = time_bin, y = value, color = injection, group = interaction(mouse_id, injection)),
      linewidth = 0.3, alpha = 0.3
    ) +
    geom_ribbon(data = group_trace, aes(x = time_bin, ymin = ymin, ymax = ymax, fill = injection),
                alpha = 0.2, color = NA) +
    geom_line(data = group_trace, aes(x = time_bin, y = mean_value, color = injection), linewidth = 1.1) +
    geom_point(data = group_trace, aes(x = time_bin, y = mean_value, color = injection), size = 1.8) +
    labs(
      title = sprintf("Floor temperature preference (bout-level) — %s", virus_val),
      subtitle = sprintf(
        "Per-mouse bin means (thin) + group mean ± SEM (%d-min bins of bout start); post-craniotomy only\n%s",
        bin_width %/% 60, .n_mice_label(df)
      ),
      x = "Bout start (elapsed thermal time, s)", y = "Mean floor temp at bout (°C)",
      color = "Injection", fill = "Injection", caption = window_caption()
    ) +
    theme_minimal()
}

# Tracking-based activity over time since arena entry (tracking_activity.R, 1-min bins):
# col = "cumulative_px" (cumulative distance) or "velocity_px_s" (mean velocity in the minute).
# Per-mouse mean of its sessions at each minute, then group mean +/- SEM across mice. Without a
# fixed window, sessions end at different times, so the right end of each curve averages fewer
# sessions; a minute is drawn only while at least 2 mice still contribute.
.ACTIVITY_TIMECOURSE <- list(
  cumulative_px = list(title = "Cumulative distance travelled", ylabel = "Cumulative distance (thermal px)",
                       file = "cumulative_distance"),
  velocity_px_s = list(title = "Velocity", ylabel = "Velocity (px/s, 1-min mean)", file = "velocity")
)

plot_activity_timecourse <- function(activity_bins, col, virus_val) {
  spec <- .ACTIVITY_TIMECOURSE[[col]]
  df <- activity_bins |>
    filter(virus == virus_val, craniotomy == "Post", injection %in% c("DCZ", "Vehicle"))
  if (nrow(df) == 0) return(NULL)
  mouse_traces <- df |>
    group_by(mouse_id, injection, minute = bin_end_s / 60) |>
    summarise(value = mean(.data[[col]], na.rm = TRUE), .groups = "drop")
  group_trace <- mouse_traces |>
    group_by(injection, minute) |>
    summarise(mean_value = mean(value), sem_value = .sem(value), n = n(), .groups = "drop") |>
    filter(n >= 2)
  ggplot() +
    geom_line(data = mouse_traces, aes(x = minute, y = value, color = injection,
                                       group = interaction(mouse_id, injection)),
              linewidth = 0.3, alpha = 0.3) +
    geom_ribbon(data = group_trace, aes(x = minute, ymin = mean_value - sem_value, ymax = mean_value + sem_value,
                                        fill = injection), alpha = 0.2, color = NA) +
    geom_line(data = group_trace, aes(x = minute, y = mean_value, color = injection), linewidth = 1.1) +
    labs(title = sprintf("%s — %s", spec$title, virus_val),
         subtitle = sprintf("Thermal tracking (every frame)  |  per-mouse means (thin) + group mean ± SEM  |  post-craniotomy\n%s",
                            .n_mice_label(df)),
         x = "Time since arena entry (min)", y = spec$ylabel,
         color = "Injection", fill = "Injection", caption = window_caption()) +
    theme_minimal()
}

# Builds all 4.1 figures: per virus, 3 frame-level outcomes, floor preference, and the two
# tracking-based activity traces (12 total).
build_timecourse_plots <- function(frames_df, bouts_df, output_dir, activity_bins) {
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

  viruses <- c("Gi", "Gq")
  save <- function(p, fname) {
    if (is.null(p)) return(message("skip (no data): ", fname))
    ggsave(file.path(output_dir, fname), p, width = 8, height = 5, dpi = 150)
  }

  for (virus_val in viruses) {
    for (col in names(.ACTIVITY_TIMECOURSE)) {
      p <- plot_activity_timecourse(activity_bins, col, virus_val)
      if (!is.null(p)) ggsave(file.path(output_dir, sprintf("timecourse_%s_%s.png", .ACTIVITY_TIMECOURSE[[col]]$file, virus_val)),
                              p, width = 8, height = 5, dpi = 150)
    }
    for (outcome in TIMECOURSE_ALL_SAMPLES) {
      save(plot_timecourse_one(frames_df, virus_val, outcome), sprintf("timecourse_%s_%s.png", outcome, virus_val))
    }
    for (outcome in TIMECOURSE_STATE_SPLITS) for (st in names(.TC_STATES)) {
      # Floor files keep the floor_preference prefix so they sort next to the bout-level figure.
      stem <- if (outcome == "tracking_floor_temp_c") "floor_preference" else outcome
      save(plot_timecourse_one(frames_df, virus_val, outcome, stationary = .TC_STATES[[st]]),
           sprintf("timecourse_%s_%s_%s.png", stem, virus_val, st))
    }

    p_floor <- plot_floor_preference_timecourse(bouts_df, virus_val)
    if (is.null(p_floor)) {
      message(sprintf("skip (no data): floor_preference / %s", virus_val))
      next
    }
    fname <- sprintf("timecourse_floor_preference_%s.png", virus_val)
    ggsave(file.path(output_dir, fname), p_floor, width = 8, height = 5, dpi = 150)
  }
}
