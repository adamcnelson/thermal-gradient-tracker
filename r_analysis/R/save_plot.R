# Every figure is saved as PNG and as vector PDF (for the Illustrator layouts). Masks
# ggplot2::ggsave for all plot code: functions in the global environment take precedence over
# attached packages, so the plot_*.R files keep calling ggsave(<name>.png, ...) unchanged.
#
# SAVE_FORMATS (env var, comma-separated, default "png,pdf") picks the formats; "pdf" alone adds
# PDFs to an existing output tree without rewriting its PNGs.
#
# PDF device: macOS quartz -- vector, Unicode text (°, Δ, −) kept as editable text. cairo_pdf
# isn't usable on this machine (R's cairo module needs XQuartz), and the default pdf() device
# has no glyphs for Δ / −.
.quartz_pdf <- function(filename, width, height, ...) {
  grDevices::quartz(type = "pdf", file = filename, width = width, height = height)
}

ggsave <- function(filename, plot = ggplot2::last_plot(), ...) {
  formats <- trimws(strsplit(Sys.getenv("SAVE_FORMATS", "png,pdf"), ",")[[1]])
  stem <- sub("\\.png$", "", filename)
  if ("png" %in% formats) ggplot2::ggsave(paste0(stem, ".png"), plot, ...)
  if ("pdf" %in% formats) ggplot2::ggsave(paste0(stem, ".pdf"), plot, device = .quartz_pdf, ...)
  invisible(filename)
}
