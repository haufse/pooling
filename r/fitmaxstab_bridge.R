#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(SpatialExtremes)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) {
  stop("Usage: Rscript fitmaxstab_bridge.R <input.json> <output.json>")
}

input_path <- args[1]
output_path <- args[2]

inp <- jsonlite::fromJSON(input_path)

data <- as.matrix(inp$data)
locations <- as.matrix(inp$locations)
ms_models <- inp$ms_models
B <- inp$B
sel_crit <- inp$sel_crit
warn_msfit <- inp$warn_msfit

if (!(ncol(data) == nrow(locations))) {
  stop("The dimensions of data and locations don't match.")
}

allowed <- c("gauss", "brown", "powexp", "cauchy", "whitmat", "bessel")
if (!all(ms_models %in% allowed)) {
  stop("Only implemented for max-stable models in 'gauss', 'brown', 'powexp', 'cauchy', 'whitmat', 'bessel'.")
}

if (!(sel_crit %in% c("TIC", "AIC"))) {
  stop("Selection criterion must be one of 'TIC', 'AIC'.")
}

fitted_ms <- list()

for (ms.mod in ms_models) {
  fit.tmp <- tryCatch(
    SpatialExtremes::fitmaxstab(data, coord = locations, cov.mod = ms.mod, warn = warn_msfit),
    error = function(e) list(fitted.values = NA, .error = conditionMessage(e))
  )

  if (!anyNA(fit.tmp$fitted.values)) {
    fitted_ms[[length(fitted_ms) + 1]] <- fit.tmp
  }
}

if (length(fitted_ms) == 0) {
  stop("None of the max-stable models could be fitted successfully.")
}

if (sel_crit == "TIC") {
  sel.vals <- sapply(fitted_ms, function(x) {
    out <- tryCatch(SpatialExtremes::TIC(x), error = function(e) NA_real_)
    out
  })
  if (all(is.na(sel.vals))) {
    sel_crit <- "AIC"
    warning("Selection criterion was changed to AIC because TIC didn't exist.")
  }
}

if (sel_crit == "AIC") {
  sel.vals <- sapply(fitted_ms, AIC)
}

model.sel <- which.min(sel.vals)
if (length(model.sel) == 0 || is.na(model.sel)) {
  stop("None of the fitted max-stable models has a valid TIC/AIC.")
}

fitted <- fitted_ms[[model.sel]]
Kovmod <- fitted$cov.mod
if (Kovmod == "Gaussian") {
  Kovmod <- "gauss"
}

parhat <- unname(fitted$fitted.values)
n.dat <- nrow(data)

if (Kovmod == "gauss") {
  cov11_hat <- parhat[1]
  cov12_hat <- parhat[2]
  cov22_hat <- parhat[3]

  X_star <- replicate(B, {
    SpatialExtremes::rmaxstab(
      n.dat,
      coord = locations,
      cov.mod = Kovmod,
      cov11 = cov11_hat,
      cov12 = cov12_hat,
      cov22 = cov22_hat
    )
  }, simplify = FALSE)
} else {
  if (Kovmod == "brown") {
    nugg_hat <- 0
    range_hat <- parhat[1]
    smooth_hat <- parhat[2]
  } else {
    nugg_hat <- parhat[1]
    range_hat <- parhat[2]
    smooth_hat <- parhat[3]
  }

  X_star <- replicate(B, {
    SpatialExtremes::rmaxstab(
      n.dat,
      coord = locations,
      cov.mod = Kovmod,
      nugget = nugg_hat,
      range = range_hat,
      smooth = smooth_hat
    )
  }, simplify = FALSE)
}

out <- list(
  X_star = lapply(X_star, unname),
  covmod = Kovmod,
  parhat = as.list(parhat)
)

jsonlite::write_json(out, output_path, auto_unbox = TRUE, digits = NA)
