library(readr)
library(dplyr)
library(tidyr)
library(stringr)
library(lubridate)

# Thermal-tracking analysis. Raw data: the data version's thermal tracking masters and bout tables
# (R/data_versions.R; DATA_VERSION env var), reshaped by load_frames() / load_bouts() into the SAME
# columns as ../r_analysis_RGB_Thermal's Stage 7 landmark masters, so every plot / model / stats
# file is shared code with that analysis (copied, not sourced: own renv). Only the temperature
# source differs:
#   mouse_surface_temp_mean_c  <- tracker mouse ROI mean (fixed-radius circle on the thermal blob),
#                                 not the RGB-registered dorsal mask
#   mouse_floor_delta_c        <- tracker mouse_minus_floor_temp_mean
#   tracking_floor_temp_c      <- tracker floor_temp_mean (identical signal on both sides)
#   bouts: dorsal_mean_c / mean_floor_temp_c <- bout_table.csv's mouse / floor bout means
# Warm-spot temperature and tail ΔT need RGB landmarks and do not exist here.
source("R/data_versions.R")
source("R/save_plot.R")
TRACKING_CSVS <- DATA_INPUTS$tracking_csvs
BOUT_CSVS <- DATA_INPUTS$bout_csvs

# Stage 7 samples stationary time only inside rest bouts (stationary stretches too short to be a
# bout are in neither its bout samples nor its non-stationary pass). TRUE keeps the thermal frames
# on that same definition -- "Stationary" = inside a bout, "Non-stationary" = stationary == FALSE --
# so the per-state figures compare like with like. FALSE keeps every stationary frame (the
# original r_analysis/ convention, see ../r_analysis_originalArchive/).
STATIONARY_BOUTS_ONLY <- TRUE

# Lanes are named like the landmark masters: session = video_file without _Front/_Back.seq,
# track = "F" / "B".
.lane_keys <- function(df) {
  df |>
    mutate(session = sub("_(Front|Back)\\.seq$", "", video_file),
           track = ifelse(grepl("_Front\\.seq$", video_file), "F", "B"))
}

# Reads one file per tracking run; a lane (video_file) present in several runs is taken from the
# last, the same rule as the RGB+thermal join (--velocity-from).
.read_runs <- function(paths, ...) {
  parts <- lapply(paths, read_csv, show_col_types = FALSE, ...)
  for (i in seq_along(parts)) {
    later <- unique(unlist(lapply(parts[-seq_len(i)], `[[`, "video_file")))
    parts[[i]] <- parts[[i]] |> filter(!video_file %in% later)
  }
  bind_rows(parts)
}

# Valid (qc_flag == "ok") tracking frames, cached: lane_window(), load_frames() and load_bouts()
# all need them.
.tracking_cache <- new.env()
tracking_ok_frames <- function() {
  if (is.null(.tracking_cache$df)) {
    cols <- cols_only(video_file = "c", frame_number = "d", elapsed_time_sec = "d",
                      mouse_surface_temp_mean = "d", floor_temp_mean = "d",
                      mouse_minus_floor_temp_mean = "d", qc_flag = "c", mouse_roi_clipped = "c",
                      mouse_id = "c", tail_id = "c", virus = "c", injection = "c", phase = "c",
                      lane = "c", seq_name_warning = "c", velocity_smooth_px_s = "d", stationary = "c")
    .tracking_cache$df <- .read_runs(TRACKING_CSVS, col_types = cols) |>
      filter(qc_flag == "ok") |>
      .lane_keys()
  }
  .tracking_cache$df
}

# ── Analysis window ──────────────────────────────────────────────────────────
#
# Sessions differ in length, which matters for totals like distance travelled. With env var
# ANALYSIS_WINDOW_SEC set (e.g. 1750), every lane is cut to [entry, entry + window] and lanes
# whose last valid tracking frame falls short of entry + window are dropped entirely, so every
# remaining session is the same length; figures go to output/<DATA_VERSION>/<window>s_post_entry/.
# Unset = whole sessions, output/<DATA_VERSION>/. Entry times are the human-verified ones Stage 7
# used (STAGE7_CONFIGS), so both analyses start every lane at the same moment. Lane coverage here
# is the thermal recording's, not the RGB video's, so a lane with short RGB video can survive the
# window in this analysis but not in the RGB+thermal one.
ANALYSIS_WINDOW_SEC <- as.numeric(Sys.getenv("ANALYSIS_WINDOW_SEC", "Inf"))

STAGE7_CONFIGS <- DATA_INPUTS$stage7_configs

# OUTPUT_ROOT (env) overrides output/<DATA_VERSION> -- for a scratch rerun only.
output_root <- function() {
  base <- Sys.getenv("OUTPUT_ROOT", file.path("output", DATA_VERSION))
  if (is.finite(ANALYSIS_WINDOW_SEC)) file.path(base, sprintf("%gs_post_entry", ANALYSIS_WINDOW_SEC)) else base
}

# Figure caption naming the window; NULL (no caption) for whole sessions.
window_caption <- function() {
  if (is.finite(ANALYSIS_WINDOW_SEC)) sprintf("Window: arena entry to entry + %g s; shorter sessions excluded", ANALYSIS_WINDOW_SEC) else NULL
}

load_entry_times <- function(paths = STAGE7_CONFIGS) {
  bind_rows(lapply(paths, function(p) {
    # Python's json writes NaN/Infinity (in fit statistics); strict JSON parsers reject them.
    txt <- paste(readLines(p, warn = FALSE), collapse = "\n")
    txt <- gsub("(?<=[:\\[,\\s])-?(NaN|Infinity)(?=\\s*[,\\]}])", "null", txt, perl = TRUE)
    cfg <- jsonlite::fromJSON(txt, simplifyVector = FALSE)
    cfg <- cfg[!startsWith(names(cfg), "_")]
    tibble(session = vapply(cfg, `[[`, "", "session_label"),
           track = vapply(cfg, `[[`, "", "track"),
           entry_time_thermal_sec = vapply(cfg, function(x) as.numeric(x$entry_time_thermal_sec), 0))
  }))
}

# One row per lane: entry time, last valid tracking frame, and whether it covers the analysis window.
lane_window <- function() {
  last <- tracking_ok_frames() |>
    group_by(session, track) |>
    summarise(last_sample_s = max(elapsed_time_sec), .groups = "drop")
  lanes <- left_join(last, load_entry_times(), by = c("session", "track"))
  if (anyNA(lanes$entry_time_thermal_sec)) {
    stop("lane_window: no Stage 7 entry time for ",
         paste(lanes$session[is.na(lanes$entry_time_thermal_sec)], collapse = ", "))
  }
  lanes |> mutate(covers_window = last_sample_s >= entry_time_thermal_sec + ANALYSIS_WINDOW_SEC)
}

# Adds entry_time_thermal_sec; with a finite window, drops lanes that don't cover it and rows
# after entry + window. time_col is the row's time; bouts starting before the cut are kept
# with their end clipped to it (their bout-level averages still include the post-cut part --
# at most one bout per lane).
apply_window <- function(df, time_col) {
  lanes <- lane_window()
  df <- df |> inner_join(lanes |> select(session, track, entry_time_thermal_sec, covers_window),
                         by = c("session", "track"))
  if (is.finite(ANALYSIS_WINDOW_SEC)) {
    df <- df |> filter(covers_window, .data[[time_col]] <= entry_time_thermal_sec + ANALYSIS_WINDOW_SEC)
    if ("bout_end_thermal_sec" %in% names(df)) {
      df <- df |> mutate(bout_end_thermal_sec = pmin(bout_end_thermal_sec, entry_time_thermal_sec + ANALYSIS_WINDOW_SEC))
    }
  }
  df |> select(-covers_window)
}

# ── Craniotomy lookup ────────────────────────────────────────────────────────
#
# Craniotomy is a per-(Mouse_ID, Date) LUT property, not selected by the
# Python-side join (src/metadata.py::join_landmark_metadata()) any more than
# it was by the legacy pipeline's join_metadata() -- same deliberate scope
# decision, see project_v8_metadata_join memory / project_brief_v6.md open
# question A. Ported from r_analysis/R/data.R::build_craniotomy_lookup() /
# join_craniotomy() rather than sourced from that sibling project (this
# workstream has its own renv and inputs, per project_brief_v8.md §5's
# "don't share r_analysis/'s renv" instruction -- code included). The only
# real change from the legacy version: the date is parsed from `session`
# (e.g. "07-28-25_4540_B_4541_F_Test3-004"), not `video_file` -- same
# leading MM-DD-YY token, same regex, so the parsing logic itself is
# unchanged.
build_craniotomy_lookup <- function(lut_csv = LUT_CSV) {
  lut <- read_csv(lut_csv, show_col_types = FALSE, col_types = cols(.default = "c"))
  lut |>
    transmute(
      mouse_id = str_trim(Mouse_ID),
      date = mdy(Date),
      craniotomy = str_trim(Craniotomy)
    ) |>
    filter(!is.na(mouse_id), !is.na(date), !is.na(craniotomy)) |>
    distinct()
}

extract_session_date <- function(session) {
  date_token <- str_extract(session, "^\\d{2}-\\d{2}-\\d{2}")
  as.Date(date_token, format = "%m-%d-%y")
}

# Left-joins `craniotomy` ("Pre-craniotomy" / "Post") onto any data frame
# that has `mouse_id` and `session` columns -- i.e. both load_frames() and
# load_bouts() output. Errors out (rather than silently dropping rows) if
# any row fails to match, same as the legacy version.
join_craniotomy <- function(df, lut_csv = LUT_CSV, allow_unmatched = FALSE) {
  lookup <- build_craniotomy_lookup(lut_csv)

  df <- df |>
    mutate(
      .session_date = extract_session_date(session),
      mouse_id = str_trim(as.character(mouse_id))
    ) |>
    left_join(lookup, by = c("mouse_id" = "mouse_id", ".session_date" = "date")) |>
    select(-.session_date)

  n_unmatched <- sum(is.na(df$craniotomy))
  if (n_unmatched > 0) {
    msg <- sprintf(
      "join_craniotomy: %d / %d rows failed to match a Craniotomy value (%.1f%%)",
      n_unmatched, nrow(df), 100 * n_unmatched / nrow(df)
    )
    if (allow_unmatched) {
      warning(msg)
    } else {
      stop(msg, "\nInspect with: df |> filter(is.na(craniotomy)) |> distinct(session, mouse_id)")
    }
  }

  df
}

# ── Nestlet lookup ───────────────────────────────────────────────────────────
#
# Nestlet (Y/N) is a per-(Mouse_ID, Date) LUT property, like Craniotomy -- same join. Every
# Pre-craniotomy session had a nestlet; Post sessions are a mix, so the DCZ/Vehicle plots are
# also drawn per nestlet tier (NESTLET_TIERS / filter_nestlet_tier()).
join_nestlet <- function(df, lut_csv = LUT_CSV) {
  lookup <- read_csv(lut_csv, show_col_types = FALSE, col_types = cols(.default = "c")) |>
    transmute(mouse_id = str_trim(Mouse_ID), date = mdy(Date), nestlet = str_trim(Nestlet)) |>
    filter(!is.na(mouse_id), !is.na(date)) |>
    distinct()
  df <- df |>
    mutate(.session_date = extract_session_date(session), mouse_id = str_trim(as.character(mouse_id))) |>
    left_join(lookup, by = c("mouse_id" = "mouse_id", ".session_date" = "date")) |>
    select(-.session_date)
  n_unmatched <- sum(is.na(df$nestlet))
  if (n_unmatched > 0) stop(sprintf("join_nestlet: %d / %d rows have no Nestlet value", n_unmatched, nrow(df)))
  df
}

NESTLET_TIERS <- c(full_dataset = "Full dataset", with_nestlet = "With nestlet", no_nestlet = "No nestlet")

filter_nestlet_tier <- function(df, tier) {
  stopifnot(tier %in% names(NESTLET_TIERS))
  switch(tier,
         full_dataset = df,
         with_nestlet = df |> filter(nestlet == "Y"),
         no_nestlet = df |> filter(nestlet == "N"))
}

# ── Frame-level data ─────────────────────────────────────────────────────────
#
# One row per valid (qc_flag == "ok") thermal tracking frame from arena entry, ~1 Hz, in the
# columns of the RGB+thermal frame master. With STATIONARY_BOUTS_ONLY, stationary frames outside
# every rest bout are dropped (see that flag). Unlike Stage 7, stationary time is sampled at
# 1 Hz too, which the per-state means don't care about and the all-states figures handle by time
# weighting (dcz_vehicle_units.R).
load_frames <- function(with_craniotomy = TRUE) {
  df <- tracking_ok_frames() |>
    transmute(session, track, frame_number,
              elapsed_time_thermal_sec = elapsed_time_sec,
              mouse_surface_temp_mean_c = mouse_surface_temp_mean,
              tracking_floor_temp_c = floor_temp_mean,
              mouse_floor_delta_c = mouse_minus_floor_temp_mean,
              velocity_smooth_px_s,
              stationary = stationary == "True",
              mouse_roi_clipped = mouse_roi_clipped == "True",
              qc_flag, mouse_id, tail_id, virus, injection, phase, lane, seq_name_warning)
  if (anyNA(df$stationary)) stop("load_frames: stationary is NA in ", sum(is.na(df$stationary)), " valid frames")
  if (STATIONARY_BOUTS_ONLY) {
    in_bout <- df |>
      select(session, track, frame_number, elapsed_time_thermal_sec) |>
      inner_join(.raw_bouts() |> select(session, track, bout_start_thermal_sec, bout_end_thermal_sec),
                 by = join_by(session, track, between(elapsed_time_thermal_sec, bout_start_thermal_sec,
                                                      bout_end_thermal_sec))) |>
      distinct(session, track, frame_number) |>
      mutate(.in_bout = TRUE)
    df <- df |>
      left_join(in_bout, by = c("session", "track", "frame_number")) |>
      filter(!stationary | coalesce(.in_bout, FALSE)) |>
      select(-.in_bout)
  }
  if (with_craniotomy) df <- join_craniotomy(df)
  # Stage 7 samples start at arena entry; drop any valid frame tracked before it.
  join_nestlet(df) |>
    apply_window("elapsed_time_thermal_sec") |>
    filter(elapsed_time_thermal_sec >= entry_time_thermal_sec)
}

# ── Bout-level data ──────────────────────────────────────────────────────────
#
# One row per rest bout from the tracker's bout_table.csv -- the same bouts Stage 7 measured (its
# bout master is built from this table), with the tracker's own bout means. Floor preference
# (mean_floor_temp_c) is the identical signal in both analyses.
.raw_bouts <- function() {
  .read_runs(BOUT_CSVS) |>
    .lane_keys() |>
    transmute(session, track, bout_id = bout_index,
              bout_start_thermal_sec = bout_start_sec, bout_end_thermal_sec = bout_end_sec,
              mean_floor_temp_c = floor_temp_mean_bout,
              dorsal_mean_c = mouse_surface_temp_mean_bout,
              mouse_floor_delta_c = mouse_minus_floor_temp_mean_bout,
              n_frames_averaged = n_samples)
}

# bout_table.csv has no metadata: joined per lane from the tracking master. Errors (rather than
# dropping rows) if a bout's lane has no valid tracking frames.
load_bouts <- function(with_craniotomy = TRUE) {
  meta <- tracking_ok_frames() |>
    distinct(session, track, mouse_id, tail_id, virus, injection, phase, lane, seq_name_warning)
  if (anyDuplicated(meta[c("session", "track")])) stop("load_bouts: lane metadata not unique per lane")
  df <- .raw_bouts() |> left_join(meta, by = c("session", "track"))
  if (anyNA(df$mouse_id)) stop("load_bouts: ", sum(is.na(df$mouse_id)), " bouts have no lane metadata")
  if (with_craniotomy) df <- join_craniotomy(df)
  join_nestlet(df) |> apply_window("bout_start_thermal_sec")
}

# ── Outcome applicability ────────────────────────────────────────────────────
#
# Every outcome here needs only a non-NA value in a qc_flag == "ok" frame (the tracker measures
# the mouse ROI and its floor ROI together in every valid frame). velocity_smooth_px_s is NaN in a
# few valid frames (2,885 of 165,129 in retrack_v3_2026-10). The RGB-only outcomes
# (warm_spot_temp_c, tail_delta_t_c) are not in this table; filter_for_outcome() keeps the same
# interface as ../r_analysis_RGB_Thermal so the shared plotting code is unchanged.
#
# Do NOT read frame-level floor preference into tracking_floor_temp_c's per-frame values without
# the state split: the stationary floor preference stays bout-level (mean_floor_temp_c), the
# moving one is the per-session median of tracking_floor_temp_c (dcz_vehicle_units.R).
OUTCOME_COLS <- c("dorsal_mean_c", "mouse_surface_temp_mean_c", "velocity_smooth_px_s", "mouse_floor_delta_c")

filter_for_outcome <- function(df, outcome) {
  stopifnot(outcome %in% OUTCOME_COLS)
  df |> filter(!is.na(.data[[outcome]]))
}
