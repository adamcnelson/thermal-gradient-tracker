# Section 4.3 — distribution / histogram plots. Run from r_analysis/.
source("R/data.R")
source("R/tracking_activity.R")
source("R/plot_distributions.R")

frames <- load_frames()
build_distribution_plots(frames, output_dir = file.path(output_root(), "distributions"),
                         tracking_frames = load_activity(frames)$frames)

cat("Done. Figures written to", file.path(output_root(), "distributions"), "\n")
cat("Velocity comes straight from the thermal tracking master.\n")
