#!/usr/bin/env Rscript
# R port of the Theil-Sen routine for cross-language parity.
#
# Reads a CSV with columns x,y (with header) from the path given as the first
# command-line argument, or from stdin, and prints "<slope> <intercept>" with
# 12 significant digits, matching the Python/Julia/Octave ports byte-for-byte.

median_exact <- function(v) {
  s <- sort(v)
  n <- length(s)
  if (n == 0L) stop("median of empty sequence")
  mid <- n %/% 2L
  if (n %% 2L == 1L) {
    return(s[mid + 1L])  # R is 1-indexed
  }
  return(0.5 * (s[mid] + s[mid + 1L]))
}

theil_sen <- function(x, y) {
  n <- length(x)
  if (n != length(y)) stop("x and y must have the same length")
  if (n < 2L) stop("need at least two points")
  slopes <- numeric(0)
  for (i in seq_len(n - 1L)) {
    for (j in (i + 1L):n) {
      dx <- x[j] - x[i]
      if (dx != 0.0) {
        slopes <- c(slopes, (y[j] - y[i]) / dx)
      }
    }
  }
  if (length(slopes) == 0L) stop("need at least two distinct x values")
  slope <- median_exact(slopes)
  intercept <- median_exact(y - slope * x)
  c(slope = slope, intercept = intercept)
}

read_xy <- function(con) {
  df <- read.csv(con, header = TRUE)
  # Coerce first two columns to numeric regardless of their names.
  x <- as.numeric(df[[1]])
  y <- as.numeric(df[[2]])
  list(x = x, y = y)
}

main <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) >= 1L) {
    con <- args[[1]]
  } else {
    con <- file("stdin")
  }
  d <- read_xy(con)
  res <- theil_sen(d$x, d$y)
  cat(sprintf("%.12g %.12g\n", res[["slope"]], res[["intercept"]]))
}

if (sys.nframe() == 0L) {
  main()
}
