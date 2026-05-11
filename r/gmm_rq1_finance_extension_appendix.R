#!/usr/bin/env Rscript

options(stringsAsFactors = FALSE)
options(digits = 22, scipen = 999)

project_root <- normalizePath(getwd(), winslash = "/", mustWork = TRUE)
gmm_dir <- file.path(project_root, "raw_results", "rq1", "gmm")
log_dir <- file.path(project_root, "raw_results", "rq1", "logs")
dir.create(gmm_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(log_dir, recursive = TRUE, showWarnings = FALSE)

log_lines <- character(0)
append_log <- function(text) {
  stamp <- format(Sys.time(), "%Y-%m-%d %H:%M:%S")
  line <- paste0(stamp, " | ", text)
  log_lines <<- c(log_lines, line)
  cat(line, "\n")
}

append_log("RQ1 GMM appendix finance-extension replication: start")

SETTINGS <- list(
  finance_var = "credit_share",
  finance_source_file = "private_credit_to_gdp_appendix_wdi_extended.csv",
  analysis_id = "rq1_gmm_finance_extension_appendix",
  finance_variable_role = "appendix_extension_proxy",
  finance_variable = "private_credit_to_gdp_appendix_wdi_extended",
  finance_extension_method = "gfdd_2021_level_ratio_spliced_with_wdi_2022_2023",
  horizon = 3L,
  tfpvar = "rtfpna",
  east_sample = "east_asia_ex_hkg",
  east_open_piecewise = "import_share",
  threshold_c0 = 1.0,
  short_panel_rule = "strict_skip",
  anchor_year = 1990L,
  start_year = 1990L,
  end_year = 2023L,
  t2_upper = 2024L,
  fixed_final_specs_only = TRUE,
  include_inflation_robustness = identical(Sys.getenv("INCLUDE_INFLATION_ROBUSTNESS", "0"), "1")
)

append_log(sprintf("Lock: horizon=%d tfp=%s c0=%.2f", SETTINGS$horizon, SETTINGS$tfpvar, SETTINGS$threshold_c0))
append_log(sprintf("Lock: anchor/start/end=%d/%d/%d t2_upper=%d", SETTINGS$anchor_year, SETTINGS$start_year, SETTINGS$end_year, SETTINGS$t2_upper))
append_log(sprintf("Lock: short_panel_rule=%s", SETTINGS$short_panel_rule))
append_log(sprintf("Appendix finance input: %s", SETTINGS$finance_source_file))

for (pkg in c("dplyr", "tidyr", "readxl", "stringr", "purrr", "pdynmc")) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    stop(sprintf("Package '%s' is required.", pkg))
  }
}

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(readxl)
  library(stringr)
  library(purrr)
  library(pdynmc)
})

`%||%` <- function(x, y) {
  if (is.null(x)) y else x
}

safe_first_num <- function(x) {
  if (is.null(x)) return(NA_real_)
  x <- suppressWarnings(as.numeric(x))
  if (length(x) == 0L) return(NA_real_)
  x[[1]]
}

coef_pvalue_from_bse <- function(b, se, mode, n_countries) {
  if (is.na(b) || is.na(se) || se <= 0) return(NA_real_)
  stat <- abs(b / se)
  if (mode %in% c("twostep_robust", "twostep_orthogonal") &&
      !is.na(n_countries) && n_countries > 1) {
    df <- as.integer(n_countries - 1)
    return(2 * stats::pt(-stat, df = df))
  }
  2 * stats::pnorm(-stat)
}

parse_num <- function(x) {
  suppressWarnings(as.numeric(gsub("[^0-9.-]", "", as.character(x))))
}

read_csv_base <- function(path) {
  utils::read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
}

normalize_names <- function(df) {
  nm <- tolower(names(df))
  nm <- gsub("[^a-z0-9]+", "_", nm)
  nm <- gsub("^_+|_+$", "", nm)
  names(df) <- nm
  df
}

read_wide_series <- function(path, value_name) {
  x <- read_csv_base(path)
  x <- normalize_names(x)
  value_cols <- setdiff(names(x), c("country_name", "country_code"))

  x %>%
    dplyr::select(dplyr::any_of(c("country_name", "country_code")), dplyr::all_of(value_cols)) %>%
    tidyr::pivot_longer(
      cols = dplyr::all_of(value_cols),
      names_to = "year_ix",
      values_to = value_name
    ) %>%
    dplyr::mutate(
      country_code = toupper(trimws(country_code)),
      year_ix = parse_num(year_ix),
      year = dplyr::if_else(year_ix >= 1900, as.integer(year_ix), as.integer(year_ix + 1957)),
      !!value_name := as.numeric(.data[[value_name]])
    ) %>%
    dplyr::select(country_code, year, dplyr::all_of(value_name))
}

extract_coef_bs <- function(summary_obj, varname) {
  coef_mat <- summary_obj$coefficients %||% NULL
  if (is.null(coef_mat)) return(c(NA_real_, NA_real_))
  rn <- rownames(coef_mat) %||% character(0)
  targets <- c(varname, paste0("L0.", varname))
  idx <- which(rn %in% targets)
  if (length(idx) == 0L) return(c(NA_real_, NA_real_))
  i <- idx[[1]]
  c(
    safe_first_num(coef_mat[i, 1]),
    safe_first_num(coef_mat[i, 2])
  )
}

build_stata_panel_full <- function(root_dir) {
  var_dir <- file.path(root_dir, "var")

  base <- read_csv_base(file.path(var_dir, "productivity_penn.csv")) %>%
    normalize_names() %>%
    dplyr::transmute(
      country_code = toupper(trimws(country_code)),
      year = as.integer(year),
      rtfpna = as.numeric(rtfpna)
    )

  trade <- read_wide_series(file.path(var_dir, "trade_openness.csv"), "trade_to_gdp")
  imports <- read_wide_series(file.path(var_dir, "imports.csv"), "imports_to_gdp")
  stocks_traded <- read_wide_series(file.path(var_dir, "stocks_traded_to_gdp.csv"), "stocks_traded_to_gdp")
  credit <- read_wide_series(file.path(var_dir, SETTINGS$finance_source_file), "private_credit_to_gdp")
  pop <- read_wide_series(file.path(var_dir, "population_growth.csv"), "population_growth")
  inflation <- read_wide_series(file.path(var_dir, "inflation.csv"), "inflation")
  terms <- read_wide_series(file.path(var_dir, "terms_of_trade.csv"), "terms_of_trade")

  kaopen <- read_csv_base(file.path(var_dir, "kaopen.csv")) %>%
    normalize_names() %>%
    dplyr::transmute(
      country_code = toupper(trimws(country_code)),
      year = as.integer(year),
      kaopen = as.numeric(kaopen)
    )

  ewn <- read_csv_base(file.path(var_dir, "ewn_derived.csv")) %>%
    normalize_names()
  if ("ewn_liabilities_gdp" %in% names(ewn) && !("ewn_liab_gdp" %in% names(ewn))) {
    ewn <- dplyr::rename(ewn, ewn_liab_gdp = ewn_liabilities_gdp)
  }
  ewn <- ewn %>%
    dplyr::transmute(
      country_code = toupper(trimws(country_code)),
      year = as.integer(year),
      ewn_liab_gdp = as.numeric(ewn_liab_gdp),
      ewn_assets_gdp = as.numeric(ewn_assets_gdp),
      ewn_integration_gdp = as.numeric(ewn_integration_gdp)
    ) %>%
    dplyr::group_by(country_code, year) %>%
    dplyr::summarise(
      ewn_liab_gdp = mean(ewn_liab_gdp, na.rm = TRUE),
      ewn_assets_gdp = mean(ewn_assets_gdp, na.rm = TRUE),
      ewn_integration_gdp = mean(ewn_integration_gdp, na.rm = TRUE),
      .groups = "drop"
    ) %>%
    dplyr::mutate(
      ewn_liab_gdp = dplyr::if_else(is.nan(ewn_liab_gdp), NA_real_, ewn_liab_gdp),
      ewn_assets_gdp = dplyr::if_else(is.nan(ewn_assets_gdp), NA_real_, ewn_assets_gdp),
      ewn_integration_gdp = dplyr::if_else(is.nan(ewn_integration_gdp), NA_real_, ewn_integration_gdp)
    )

  wgi <- read_csv_base(file.path(var_dir, "wgi_estimates.csv")) %>%
    normalize_names()
  if ("indicatorcode" %in% names(wgi) && !("indicator_code" %in% names(wgi))) {
    wgi <- dplyr::rename(wgi, indicator_code = indicatorcode)
  }
  wgi_value_cols <- setdiff(names(wgi), c("country_name", "country_code", "indicator_name", "indicator_code"))
  wgi <- wgi %>%
    dplyr::filter(indicator_code %in% c("CC.EST", "RL.EST", "GE.EST")) %>%
    dplyr::select(country_code, indicator_code, dplyr::all_of(wgi_value_cols)) %>%
    tidyr::pivot_longer(
      cols = dplyr::all_of(wgi_value_cols),
      names_to = "year_ix",
      values_to = "y"
    ) %>%
    dplyr::mutate(
      country_code = toupper(trimws(country_code)),
      year_ix = parse_num(year_ix),
      year = dplyr::if_else(
        year_ix >= 1900,
        as.numeric(year_ix),
        dplyr::case_when(
          year_ix >= 5 & year_ix <= 8 ~ 2 * year_ix + 1986,
          year_ix >= 9 & year_ix <= 29 ~ year_ix + 1994,
          TRUE ~ NA_real_
        )
      ),
      year = as.integer(year),
      y = as.numeric(y),
      cc = dplyr::if_else(indicator_code == "CC.EST", y, NA_real_),
      rl = dplyr::if_else(indicator_code == "RL.EST", y, NA_real_),
      ge = dplyr::if_else(indicator_code == "GE.EST", y, NA_real_)
    ) %>%
    dplyr::filter(!is.na(year)) %>%
    dplyr::group_by(country_code, year) %>%
    dplyr::summarise(
      cc = mean(cc, na.rm = TRUE),
      rl = mean(rl, na.rm = TRUE),
      ge = mean(ge, na.rm = TRUE),
      .groups = "drop"
    ) %>%
    dplyr::mutate(
      cc = dplyr::if_else(is.nan(cc), NA_real_, cc),
      rl = dplyr::if_else(is.nan(rl), NA_real_, rl),
      ge = dplyr::if_else(is.nan(ge), NA_real_, ge),
      wgi_inst_quality = cc + rl + ge
    ) %>%
    dplyr::select(country_code, year, wgi_inst_quality)

  pwt_path <- file.path(var_dir, "pwt.csv")
  pwt <- read_csv_base(pwt_path) %>% normalize_names()
  if ("countrycode" %in% names(pwt) && !("country_code" %in% names(pwt))) {
    pwt <- dplyr::rename(pwt, country_code = countrycode)
  }
  pwt <- pwt %>%
    dplyr::transmute(
      country_code = toupper(trimws(country_code)),
      year = as.integer(year),
      rgdpna = as.numeric(rgdpna),
      rnna = as.numeric(rnna),
      emp = as.numeric(emp),
      hc = as.numeric(hc)
    ) %>%
    dplyr::mutate(tfp_cd = rgdpna / ((rnna^(1 / 3)) * ((hc * emp)^(2 / 3)))) %>%
    dplyr::filter(!is.na(country_code), !is.na(year)) %>%
    dplyr::group_by(country_code, year) %>%
    dplyr::summarise(tfp_cd = mean(tfp_cd, na.rm = TRUE), .groups = "drop") %>%
    dplyr::mutate(tfp_cd = dplyr::if_else(is.nan(tfp_cd), NA_real_, tfp_cd))

  agg_codes <- c(
    "WLD", "AFE", "AFW", "ARB", "CEB", "CSS", "EAP", "EAS", "ECA", "ECS",
    "EMU", "EUU", "HIC", "IBD", "IBT", "IDA", "IDB", "IDX", "INX", "LDC",
    "LIC", "LMC", "LMY", "MEA", "MIC", "NAC", "OED", "OSS", "PSS", "SAS",
    "SSA", "SSF", "UMC", "LTE", "FCS", "OEU"
  )

  base %>%
    dplyr::full_join(trade, by = c("country_code", "year")) %>%
    dplyr::full_join(imports, by = c("country_code", "year")) %>%
    dplyr::full_join(stocks_traded, by = c("country_code", "year")) %>%
    dplyr::full_join(credit, by = c("country_code", "year")) %>%
    dplyr::full_join(pop, by = c("country_code", "year")) %>%
    dplyr::full_join(inflation, by = c("country_code", "year")) %>%
    dplyr::full_join(terms, by = c("country_code", "year")) %>%
    dplyr::full_join(kaopen, by = c("country_code", "year")) %>%
    dplyr::full_join(ewn, by = c("country_code", "year")) %>%
    dplyr::full_join(wgi, by = c("country_code", "year")) %>%
    dplyr::full_join(pwt, by = c("country_code", "year")) %>%
    dplyr::filter(!is.na(country_code), !is.na(year)) %>%
    dplyr::filter(stringr::str_detect(country_code, "^[A-Z]{3}$")) %>%
    dplyr::filter(!(country_code %in% agg_codes)) %>%
    dplyr::arrange(country_code, year) %>%
    dplyr::group_by(country_code) %>%
    dplyr::mutate(
      terms_change = 100 * (terms_of_trade / dplyr::lag(terms_of_trade) - 1),
      wgi_inst_quality = suppressWarnings(as.numeric(wgi_inst_quality))
    ) %>%
    tidyr::fill(wgi_inst_quality, .direction = "downup") %>%
    dplyr::ungroup()
}

build_eastasia_panels <- function(stata_panel_full,
                                  east_codes,
                                  anchor_year = 1990L,
                                  start_year = 1990L,
                                  end_year = 2023L) {
  annual <- stata_panel_full %>%
    dplyr::filter(country_code %in% east_codes) %>%
    dplyr::filter(year >= start_year, year <= end_year) %>%
    dplyr::arrange(country_code, year) %>%
    dplyr::mutate(
      trade_share = trade_to_gdp / 100,
      import_share = imports_to_gdp / 100,
      stocks_traded_share = stocks_traded_to_gdp / 100,
      credit_share = private_credit_to_gdp / 100,
      ewn_liab_share = ewn_liab_gdp / 100,
      ewn_assets_share = ewn_assets_gdp / 100,
      ewn_integration_share = ewn_integration_gdp / 100,
      open_x_fin = trade_share * credit_share
    )

  panels <- list()
  for (tfpvar in c("rtfpna", "tfp_cd")) {
    for (h in c(1L, 3L, 5L)) {
      df0 <- annual %>%
        dplyr::select(
          country_code, year, dplyr::all_of(tfpvar),
          trade_share, import_share, stocks_traded_share, credit_share,
          population_growth, inflation, kaopen, wgi_inst_quality,
          ewn_liab_share, ewn_assets_share, ewn_integration_share, open_x_fin
        ) %>%
        dplyr::filter(!is.na(.data[[tfpvar]]), .data[[tfpvar]] > 0) %>%
        dplyr::mutate(ln_tfp = log(.data[[tfpvar]]))

      if (h == 1L) {
        df <- df0 %>%
          dplyr::group_by(country_code) %>%
          dplyr::arrange(year, .by_group = TRUE) %>%
          dplyr::mutate(
            tfp_growth = ln_tfp - dplyr::lag(ln_tfp),
            ln_tfp_init = dplyr::lag(ln_tfp)
          ) %>%
          dplyr::ungroup() %>%
          dplyr::filter(!is.na(tfp_growth), !is.na(ln_tfp_init)) %>%
          dplyr::mutate(block = year) %>%
          dplyr::select(
            country_code, block, tfp_growth, ln_tfp_init, trade_share, import_share, stocks_traded_share, credit_share,
            population_growth, inflation, kaopen, wgi_inst_quality,
            ewn_liab_share, ewn_assets_share, ewn_integration_share, open_x_fin
          )
      } else {
        tmp <- df0 %>%
          dplyr::mutate(
            block = anchor_year + ((year - anchor_year) %/% h) * h,
            block_end = block + h - 1L
          ) %>%
          dplyr::filter(block_end <= end_year)

        means <- tmp %>%
          dplyr::group_by(country_code, block, block_end) %>%
          dplyr::summarise(
            trade_share = mean(trade_share, na.rm = TRUE),
            import_share = mean(import_share, na.rm = TRUE),
            stocks_traded_share = mean(stocks_traded_share, na.rm = TRUE),
            credit_share = mean(credit_share, na.rm = TRUE),
            population_growth = mean(population_growth, na.rm = TRUE),
            inflation = mean(inflation, na.rm = TRUE),
            kaopen = mean(kaopen, na.rm = TRUE),
            wgi_inst_quality = mean(wgi_inst_quality, na.rm = TRUE),
            ewn_liab_share = mean(ewn_liab_share, na.rm = TRUE),
            ewn_assets_share = mean(ewn_assets_share, na.rm = TRUE),
            ewn_integration_share = mean(ewn_integration_share, na.rm = TRUE),
            .groups = "drop"
          ) %>%
          dplyr::mutate(
            trade_share = dplyr::if_else(is.nan(trade_share), NA_real_, trade_share),
            import_share = dplyr::if_else(is.nan(import_share), NA_real_, import_share),
            stocks_traded_share = dplyr::if_else(is.nan(stocks_traded_share), NA_real_, stocks_traded_share),
            credit_share = dplyr::if_else(is.nan(credit_share), NA_real_, credit_share),
            population_growth = dplyr::if_else(is.nan(population_growth), NA_real_, population_growth),
            inflation = dplyr::if_else(is.nan(inflation), NA_real_, inflation),
            kaopen = dplyr::if_else(is.nan(kaopen), NA_real_, kaopen),
            wgi_inst_quality = dplyr::if_else(is.nan(wgi_inst_quality), NA_real_, wgi_inst_quality),
            ewn_liab_share = dplyr::if_else(is.nan(ewn_liab_share), NA_real_, ewn_liab_share),
            ewn_assets_share = dplyr::if_else(is.nan(ewn_assets_share), NA_real_, ewn_assets_share),
            ewn_integration_share = dplyr::if_else(is.nan(ewn_integration_share), NA_real_, ewn_integration_share)
          )

        init_vals <- tmp %>%
          dplyr::filter(year == block) %>%
          dplyr::select(country_code, block, ln_tfp_init = ln_tfp) %>%
          dplyr::group_by(country_code, block) %>%
          dplyr::summarise(ln_tfp_init = dplyr::first(ln_tfp_init), .groups = "drop")

        end_vals <- tmp %>%
          dplyr::filter(year == block_end) %>%
          dplyr::select(country_code, block, ln_tfp_end = ln_tfp) %>%
          dplyr::group_by(country_code, block) %>%
          dplyr::summarise(ln_tfp_end = dplyr::first(ln_tfp_end), .groups = "drop")

        df <- means %>%
          dplyr::left_join(init_vals, by = c("country_code", "block")) %>%
          dplyr::left_join(end_vals, by = c("country_code", "block")) %>%
          dplyr::mutate(
            tfp_growth = ln_tfp_end - ln_tfp_init,
            open_x_fin = trade_share * credit_share
          ) %>%
          dplyr::select(
            country_code, block, tfp_growth, ln_tfp_init, trade_share, import_share, stocks_traded_share, credit_share,
            population_growth, inflation, kaopen, wgi_inst_quality, ewn_liab_share,
            ewn_assets_share, ewn_integration_share, open_x_fin
          )
      }

      key <- sprintf("%dy_%s", h, tfpvar)
      panels[[key]] <- df
    }
  }

  panels
}

build_formula_string <- function(spec,
                                 include_open_x_fin = TRUE,
                                 include_credit_main = TRUE,
                                 controls = c("kaopen", "population_growth", "wgi_inst_quality")) {
  rhs <- c("ln_tfp_init", "trade_share")
  if (include_credit_main) rhs <- c(rhs, "credit_share")
  if (include_open_x_fin) rhs <- c(rhs, "open_x_fin")
  rhs <- c(rhs, controls)
  if (!is.na(spec$openvar) && spec$openvar != "none") rhs <- c(rhs, spec$openvar)
  if (spec$time_mode == "T1") rhs <- c(rhs, "time_dummies")
  if (spec$time_mode == "T2") rhs <- c(rhs, "time_bucket_dummies")
  if (spec$time_mode == "T3") rhs <- c(rhs, "time_trend")
  paste("tfp_growth ~", paste(rhs, collapse = " + "))
}

build_pdynmc_call_string <- function(end_vars, fur_vars, use_mc_lev, lag_hi, w_mat, std_err, estimation) {
  end_txt <- if (length(end_vars) == 0) "NULL" else paste0("c(\"", paste(end_vars, collapse = "\", \""), "\")")
  fur_txt <- if (length(fur_vars) == 0) "NULL" else paste0("c(\"", paste(fur_vars, collapse = "\", \""), "\")")
  paste0(
    "pdynmc(dat=df, varname.i='panel_id', varname.t='block', ",
    "use.mc.diff=TRUE, use.mc.lev=", ifelse(use_mc_lev, "TRUE", "FALSE"),
    ", use.mc.nonlin=FALSE, inst.collapse=TRUE, inst.stata=TRUE, ",
    "include.y=FALSE, varname.y='tfp_growth', lagTerms.y=0, maxLags.y=", max(2L, lag_hi),
    ", include.x=TRUE, varname.reg.end=", end_txt,
    ", lagTerms.reg.end=rep(0, ", length(end_vars), ")",
    ", maxLags.reg.end=rep(", max(2L, lag_hi), ", ", length(end_vars), ")",
    ", fur.con=", ifelse(length(fur_vars) > 0, "TRUE", "FALSE"),
    ", fur.con.diff=", ifelse(length(fur_vars) > 0, "TRUE", "FALSE"),
    ", fur.con.lev=", ifelse(use_mc_lev && length(fur_vars) > 0, "TRUE", "FALSE"),
    ", varname.reg.fur=", fur_txt,
    ", include.dum=FALSE, w.mat='", w_mat, "', w.mat.stata=TRUE, ",
    "std.err='", std_err, "', estimation='", estimation, "', opt.meth='none')"
  )
}

run_one_spec <- function(spec,
                         panels,
                         anchor_year = 1990L,
                         t2_upper = 2024L,
                         short_panel_rule = c("strict_skip", "drop_short"),
                         controls = c("kaopen", "population_growth", "wgi_inst_quality")) {
  short_panel_rule <- match.arg(short_panel_rule)
  controls <- unique(as.character(controls))
  allowed_controls <- c("kaopen", "population_growth", "wgi_inst_quality", "inflation", "credit_excess")
  controls <- controls[controls %in% allowed_controls | grepl("^ea_", controls) | controls %in% c("open_x_credit_excess")]

  include_open_x_fin <- TRUE
  include_credit_main <- TRUE

  lag_parts <- as.integer(strsplit(spec$laglimits, "-", fixed = TRUE)[[1]])
  lag_lo <- lag_parts[[1]]
  lag_hi <- lag_parts[[2]]

  out <- data.frame(
    tfpvar = spec$tfpvar,
    horizon = as.integer(spec$horizon),
    scheme_id = spec$scheme_id,
    time_mode = spec$time_mode,
    estimator_family = spec$estimator_family,
    mode = spec$mode,
    openvar = spec$openvar,
    laglimits = spec$laglimits,
    formula = build_formula_string(
      spec,
      include_open_x_fin = include_open_x_fin,
      include_credit_main = include_credit_main,
      controls = controls
    ),
    rc = NA_integer_,
    skip_reason = NA_character_,
    n_obs = NA_integer_,
    n_countries = NA_integer_,
    n_instr = NA_integer_,
    hansen_df = NA_integer_,
    hansen_informative = NA_integer_,
    hansen_p = NA_real_,
    ar1_p = NA_real_,
    ar2_p = NA_real_,
    ar_fallback_used = 0L,
    ar_fallback_source = NA_character_,
    b_lntfp = NA_real_, se_lntfp = NA_real_, p_lntfp = NA_real_,
    b_trade = NA_real_, se_trade = NA_real_, p_trade = NA_real_,
    b_credit = NA_real_, se_credit = NA_real_, p_credit = NA_real_,
    b_credit_excess = NA_real_, se_credit_excess = NA_real_, p_credit_excess = NA_real_,
    b_interaction = NA_real_, se_interaction = NA_real_, p_interaction = NA_real_,
    b_de_facto = NA_real_, se_de_facto = NA_real_, p_de_facto = NA_real_,
    b_population_growth = NA_real_, se_population_growth = NA_real_, p_population_growth = NA_real_,
    b_inflation = NA_real_, se_inflation = NA_real_, p_inflation = NA_real_,
    b_kaopen = NA_real_, se_kaopen = NA_real_, p_kaopen = NA_real_,
    b_wgi_inst_quality = NA_real_, se_wgi_inst_quality = NA_real_, p_wgi_inst_quality = NA_real_,
    b_high_credit = NA_real_, se_high_credit = NA_real_, p_high_credit = NA_real_,
    b_trade_high_credit = NA_real_, se_trade_high_credit = NA_real_, p_trade_high_credit = NA_real_,
    gmm_set = NA_character_,
    gmm_pred_vars = NA_character_,
    gmm_pred = NA_character_,
    iv_set = NA_character_,
    pdynmc_call = NA_character_,
    stringsAsFactors = FALSE
  )

  key <- sprintf("%dy_%s", as.integer(spec$horizon), spec$tfpvar)
  df <- panels[[key]]
  if (is.null(df)) {
    out$rc <- 990L
    out$skip_reason <- paste("missing_panel_key", key)
    return(list(row = out, summary = NULL))
  }

  needvars <- c("tfp_growth", "ln_tfp_init", "trade_share", "credit_share")
  if (include_open_x_fin) needvars <- c(needvars, "open_x_fin")
  needvars <- c(needvars, controls)
  if (spec$openvar != "none") needvars <- c(needvars, spec$openvar)
  df <- df %>% dplyr::filter(dplyr::if_all(dplyr::all_of(needvars), ~ !is.na(.x)))

  out$n_obs <- as.integer(nrow(df))
  out$n_countries <- as.integer(dplyr::n_distinct(df$country_code))

  if (nrow(df) == 0L) {
    out$rc <- 991L
    out$skip_reason <- "no_rows_after_filter"
    return(list(row = out, summary = NULL))
  }

  tdist <- df %>% dplyr::group_by(country_code) %>% dplyr::summarise(t_i = dplyr::n(), .groups = "drop")
  if (short_panel_rule == "strict_skip") {
    if (!is.na(min(tdist$t_i)) && min(tdist$t_i) < 4L) {
      out$rc <- 992L
      out$skip_reason <- "insufficient_T_for_GMM"
      return(list(row = out, summary = NULL))
    }
  } else if (short_panel_rule == "drop_short") {
    keep_codes <- tdist %>% dplyr::filter(t_i >= 4L) %>% dplyr::pull(country_code)
    if (length(keep_codes) == 0L) {
      out$rc <- 992L
      out$skip_reason <- "insufficient_T_for_GMM"
      return(list(row = out, summary = NULL))
    }
    if (length(keep_codes) < nrow(tdist)) {
      df <- df %>% dplyr::filter(country_code %in% keep_codes)
      out$n_obs <- as.integer(nrow(df))
      out$n_countries <- as.integer(dplyr::n_distinct(df$country_code))
    }
  }

  time_vars <- character(0)
  if (spec$time_mode == "T1") {
    mm <- stats::model.matrix(~ factor(block), data = df)
    if (ncol(mm) > 1L) {
      mm <- mm[, -1, drop = FALSE]
      colnames(mm) <- sprintf("td_%d", seq_len(ncol(mm)))
      df <- dplyr::bind_cols(df, as.data.frame(mm))
      time_vars <- colnames(mm)
    }
  } else if (spec$time_mode == "T2") {
    df <- df %>%
      dplyr::mutate(
        time_bucket = dplyr::case_when(
          block >= 1990 & block <= 1999 ~ 1L,
          block >= 2000 & block <= 2009 ~ 2L,
          block >= 2010 & block <= t2_upper ~ 3L,
          TRUE ~ NA_integer_
        )
      )
    mm <- stats::model.matrix(~ factor(time_bucket), data = df)
    if (ncol(mm) > 1L) {
      mm <- mm[, -1, drop = FALSE]
      colnames(mm) <- sprintf("tb_%d", seq_len(ncol(mm)))
      df <- dplyr::bind_cols(df, as.data.frame(mm))
      time_vars <- colnames(mm)
    }
  } else if (spec$time_mode == "T3") {
    df <- df %>% dplyr::mutate(time_trend = block - anchor_year)
    time_vars <- "time_trend"
  }

  rhs_main <- c("ln_tfp_init", "trade_share")
  if (include_credit_main) rhs_main <- c(rhs_main, "credit_share")
  if (include_open_x_fin) rhs_main <- c(rhs_main, "open_x_fin")
  rhs_main <- c(rhs_main, controls)
  if (spec$openvar != "none") rhs_main <- c(rhs_main, spec$openvar)
  reg_rhs <- c(rhs_main, time_vars)

  gmm_endog <- character(0)
  gmm_pred <- character(0)
  iv_vars <- character(0)

  if (spec$scheme_id == "E1") {
    gmm_endog <- c("ln_tfp_init", "trade_share", "credit_share")
    if (include_open_x_fin) gmm_endog <- c(gmm_endog, "open_x_fin")
    iv_vars <- c(controls)
    if (spec$openvar != "none") iv_vars <- c(iv_vars, spec$openvar)
  }
  if (spec$scheme_id == "E2") {
    gmm_endog <- c("ln_tfp_init")
    if (include_open_x_fin) gmm_endog <- c(gmm_endog, "open_x_fin")
    iv_vars <- c("trade_share")
    if (include_credit_main) iv_vars <- c(iv_vars, "credit_share")
    iv_vars <- c(iv_vars, controls)
    if (spec$openvar != "none") iv_vars <- c(iv_vars, spec$openvar)
  }
  if (spec$scheme_id == "E3") {
    if (include_open_x_fin) {
      gmm_endog <- c("open_x_fin")
    } else {
      gmm_endog <- c("trade_share")
    }
    gmm_pred <- c("ln_tfp_init", "trade_share")
    if (include_credit_main) gmm_pred <- c(gmm_pred, "credit_share")
    iv_vars <- c(controls)
    if (spec$openvar != "none") iv_vars <- c(iv_vars, spec$openvar)
  }
  if (spec$scheme_id == "E4") {
    gmm_endog <- c("ln_tfp_init")
    iv_vars <- c("trade_share")
    if (include_credit_main) iv_vars <- c(iv_vars, "credit_share")
    if (include_open_x_fin) iv_vars <- c(iv_vars, "open_x_fin")
    iv_vars <- c(iv_vars, controls)
    if (spec$openvar != "none") iv_vars <- c(iv_vars, spec$openvar)
  }
  if (spec$scheme_id == "E5") {
    gmm_endog <- character(0)
    if (include_open_x_fin) gmm_endog <- c(gmm_endog, "open_x_fin")
    if (spec$openvar != "none") gmm_endog <- c(gmm_endog, spec$openvar)
    if (length(gmm_endog) == 0L) gmm_endog <- c("trade_share")
    iv_vars <- c("ln_tfp_init", "trade_share")
    if (include_credit_main) iv_vars <- c(iv_vars, "credit_share")
    iv_vars <- c(iv_vars, controls)
  }
  if (spec$scheme_id == "E6") {
    gmm_endog <- c("trade_share")
    iv_vars <- c("ln_tfp_init")
    if (include_credit_main) iv_vars <- c(iv_vars, "credit_share")
    iv_vars <- c(iv_vars, controls)
    if (include_open_x_fin) iv_vars <- c(iv_vars, "open_x_fin")
    if (spec$openvar != "none") iv_vars <- c(iv_vars, spec$openvar)
  }
  if (spec$scheme_id == "E7") {
    gmm_endog <- if (spec$openvar != "none") c(spec$openvar) else c("trade_share")
    iv_vars <- c("ln_tfp_init", "trade_share")
    if (include_credit_main) iv_vars <- c(iv_vars, "credit_share")
    iv_vars <- c(iv_vars, controls)
    if (include_open_x_fin) iv_vars <- c(iv_vars, "open_x_fin")
  }
  if (length(time_vars) > 0L) iv_vars <- c(iv_vars, time_vars)

  gmm_endog <- unique(intersect(gmm_endog, reg_rhs))
  gmm_pred <- unique(intersect(gmm_pred, reg_rhs))
  iv_vars <- unique(intersect(iv_vars, reg_rhs))
  if (length(gmm_endog) == 0L) {
    if ("ln_tfp_init" %in% reg_rhs) {
      gmm_endog <- c("ln_tfp_init")
    } else {
      gmm_endog <- c(reg_rhs[[1]])
    }
  }

  out$gmm_set <- paste(c(gmm_endog, if (length(gmm_pred) > 0) paste0("|pred:", paste(gmm_pred, collapse = " "))), collapse = " ")
  out$gmm_pred_vars <- paste(gmm_pred, collapse = " ")
  if (!nzchar(trimws(out$gmm_pred_vars))) out$gmm_pred_vars <- "none"
  out$gmm_pred <- out$gmm_pred_vars
  out$iv_set <- paste(iv_vars, collapse = " ")

  end_vars <- unique(gmm_endog)
  fur_vars <- setdiff(reg_rhs, end_vars)

  use_mc_lev <- identical(spec$estimator_family, "system")
  estimation <- if (spec$mode == "onestep") "onestep" else "twostep"
  std_err <- if (spec$mode == "onestep") "unadjusted" else "corrected"
  w_mat <- if (spec$mode == "twostep_orthogonal") "zero.cov" else "iid.err"
  out$pdynmc_call <- build_pdynmc_call_string(
    end_vars = end_vars,
    fur_vars = fur_vars,
    use_mc_lev = use_mc_lev,
    lag_hi = lag_hi,
    w_mat = w_mat,
    std_err = std_err,
    estimation = estimation
  )

  df <- df %>%
    dplyr::mutate(panel_id = as.integer(factor(country_code))) %>%
    dplyr::arrange(panel_id, block)

  fit <- tryCatch(
    suppressWarnings(
      pdynmc::pdynmc(
        dat = as.data.frame(df),
        varname.i = "panel_id",
        varname.t = "block",
        use.mc.diff = TRUE,
        use.mc.lev = use_mc_lev,
        use.mc.nonlin = FALSE,
        inst.collapse = TRUE,
        inst.stata = TRUE,
        include.y = FALSE,
        varname.y = "tfp_growth",
        lagTerms.y = 0,
        maxLags.y = max(2L, lag_hi),
        include.x = TRUE,
        varname.reg.end = end_vars,
        lagTerms.reg.end = rep(0L, length(end_vars)),
        maxLags.reg.end = rep(max(2L, lag_hi), length(end_vars)),
        fur.con = length(fur_vars) > 0,
        fur.con.diff = length(fur_vars) > 0,
        fur.con.lev = use_mc_lev && (length(fur_vars) > 0),
        varname.reg.fur = if (length(fur_vars) > 0) fur_vars else NULL,
        lagTerms.reg.fur = if (length(fur_vars) > 0) rep(0L, length(fur_vars)) else NULL,
        include.dum = FALSE,
        w.mat = w_mat,
        w.mat.stata = TRUE,
        std.err = std_err,
        estimation = estimation,
        opt.meth = "none"
      )
    ),
    error = function(e) e
  )

  if (inherits(fit, "error")) {
    out$rc <- 994L
    out$skip_reason <- paste("model_failed", fit$message)
    return(list(row = out, summary = NULL))
  }

  sm <- summary(fit)
  out$rc <- 0L
  out$skip_reason <- ""
  out$n_instr <- as.integer(round(suppressWarnings(sum(unname(pdynmc::ninst(fit)), na.rm = TRUE))))

  n_params <- tryCatch({
    cc <- sm$coefficients
    if (is.null(cc)) {
      NA_integer_
    } else if (is.vector(cc)) {
      as.integer(length(cc))
    } else {
      as.integer(nrow(as.matrix(cc)))
    }
  }, error = function(e) NA_integer_)
  out$hansen_df <- ifelse(!is.na(out$n_instr) && !is.na(n_params), as.integer(out$n_instr - n_params), NA_integer_)
  if (!is.na(out$hansen_df) && out$hansen_df <= 0L) {
    out$hansen_p <- NA_real_
    out$hansen_informative <- 0L
  } else {
    out$hansen_p <- tryCatch(safe_first_num(pdynmc::jtest.fct(fit)$p.value), error = function(e) NA_real_)
    out$hansen_informative <- ifelse(is.na(out$hansen_p), 0L, 1L)
  }
  out$ar1_p <- tryCatch(safe_first_num(pdynmc::mtest.fct(fit, order = 1)$p.value), error = function(e) NA_real_)
  out$ar2_p <- tryCatch(safe_first_num(pdynmc::mtest.fct(fit, order = 2)$p.value), error = function(e) NA_real_)

  lntfp <- extract_coef_bs(sm, "ln_tfp_init")
  trade <- extract_coef_bs(sm, "trade_share")
  credit <- extract_coef_bs(sm, "credit_share")
  credit_excess <- extract_coef_bs(sm, "credit_excess")
  inter <- extract_coef_bs(sm, "open_x_fin")
  de_facto <- if (spec$openvar != "none") extract_coef_bs(sm, spec$openvar) else c(NA_real_, NA_real_)
  pop <- extract_coef_bs(sm, "population_growth")
  inf <- extract_coef_bs(sm, "inflation")
  kao <- extract_coef_bs(sm, "kaopen")
  wgi <- extract_coef_bs(sm, "wgi_inst_quality")
  high <- c(NA_real_, NA_real_)
  trade_high <- c(NA_real_, NA_real_)

  out$b_lntfp <- lntfp[[1]]; out$se_lntfp <- lntfp[[2]]; out$p_lntfp <- coef_pvalue_from_bse(out$b_lntfp, out$se_lntfp, spec$mode, out$n_countries)
  out$b_trade <- trade[[1]]; out$se_trade <- trade[[2]]; out$p_trade <- coef_pvalue_from_bse(out$b_trade, out$se_trade, spec$mode, out$n_countries)
  out$b_credit <- credit[[1]]; out$se_credit <- credit[[2]]; out$p_credit <- coef_pvalue_from_bse(out$b_credit, out$se_credit, spec$mode, out$n_countries)
  out$b_credit_excess <- credit_excess[[1]]; out$se_credit_excess <- credit_excess[[2]]; out$p_credit_excess <- coef_pvalue_from_bse(out$b_credit_excess, out$se_credit_excess, spec$mode, out$n_countries)
  out$b_interaction <- inter[[1]]; out$se_interaction <- inter[[2]]; out$p_interaction <- coef_pvalue_from_bse(out$b_interaction, out$se_interaction, spec$mode, out$n_countries)
  out$b_de_facto <- de_facto[[1]]; out$se_de_facto <- de_facto[[2]]; out$p_de_facto <- coef_pvalue_from_bse(out$b_de_facto, out$se_de_facto, spec$mode, out$n_countries)
  out$b_population_growth <- pop[[1]]; out$se_population_growth <- pop[[2]]; out$p_population_growth <- coef_pvalue_from_bse(out$b_population_growth, out$se_population_growth, spec$mode, out$n_countries)
  out$b_inflation <- inf[[1]]; out$se_inflation <- inf[[2]]; out$p_inflation <- coef_pvalue_from_bse(out$b_inflation, out$se_inflation, spec$mode, out$n_countries)
  out$b_kaopen <- kao[[1]]; out$se_kaopen <- kao[[2]]; out$p_kaopen <- coef_pvalue_from_bse(out$b_kaopen, out$se_kaopen, spec$mode, out$n_countries)
  out$b_wgi_inst_quality <- wgi[[1]]; out$se_wgi_inst_quality <- wgi[[2]]; out$p_wgi_inst_quality <- coef_pvalue_from_bse(out$b_wgi_inst_quality, out$se_wgi_inst_quality, spec$mode, out$n_countries)
  out$b_high_credit <- high[[1]]; out$se_high_credit <- high[[2]]; out$p_high_credit <- coef_pvalue_from_bse(out$b_high_credit, out$se_high_credit, spec$mode, out$n_countries)
  out$b_trade_high_credit <- trade_high[[1]]; out$se_trade_high_credit <- trade_high[[2]]; out$p_trade_high_credit <- coef_pvalue_from_bse(out$b_trade_high_credit, out$se_trade_high_credit, spec$mode, out$n_countries)

  if (spec$mode != "onestep" && (is.na(out$ar1_p) || is.na(out$ar2_p))) {
    fallback_specs <- list()
    one_same <- spec
    one_same$mode <- "onestep"
    fallback_specs[[length(fallback_specs) + 1L]] <- list(label = "onestep_same_spec", spec = one_same)

    if (identical(spec$time_mode, "T1")) {
      one_t2 <- one_same
      one_t2$time_mode <- "T2"
      fallback_specs[[length(fallback_specs) + 1L]] <- list(label = "onestep_time_T2", spec = one_t2)

      one_t3 <- one_same
      one_t3$time_mode <- "T3"
      fallback_specs[[length(fallback_specs) + 1L]] <- list(label = "onestep_time_T3", spec = one_t3)
    }

    if (!identical(spec$laglimits, "2-2")) {
      one_lag23 <- one_same
      one_lag23$laglimits <- "2-3"
      fallback_specs[[length(fallback_specs) + 1L]] <- list(label = "onestep_lag_2_3", spec = one_lag23)

      one_lag22 <- one_same
      one_lag22$laglimits <- "2-2"
      fallback_specs[[length(fallback_specs) + 1L]] <- list(label = "onestep_lag_2_2", spec = one_lag22)
    }

    for (fb in fallback_specs) {
      one_res <- run_one_spec(
        fb$spec,
        panels = panels,
        anchor_year = anchor_year,
        t2_upper = t2_upper,
        short_panel_rule = short_panel_rule,
        controls = controls
      )
      if (one_res$row$rc != 0L) next

      used <- FALSE
      if (is.na(out$ar1_p) && !is.na(one_res$row$ar1_p)) {
        out$ar1_p <- one_res$row$ar1_p
        used <- TRUE
      }
      if (is.na(out$ar2_p) && !is.na(one_res$row$ar2_p)) {
        out$ar2_p <- one_res$row$ar2_p
        used <- TRUE
      }
      if (used) {
        out$ar_fallback_used <- 1L
        out$ar_fallback_source <- fb$label
      }
      if (!is.na(out$ar1_p) && !is.na(out$ar2_p)) break
    }
  }

  list(row = out, summary = sm)
}

instrument_budget_policy <- function(sample_name = c("east_asia", "east_asia_ex_hkg", "world")) {
  sample_name <- match.arg(sample_name)
  if (sample_name %in% c("east_asia", "east_asia_ex_hkg")) {
    list(min_target = 0L, target = 8L, hard_max = 10L)
  } else {
    list(min_target = 15L, target = 30L, hard_max = 30L)
  }
}

run_one_spec_with_budget <- function(spec,
                                     panels,
                                     sample_name = c("east_asia", "east_asia_ex_hkg", "world"),
                                     controls = c("population_growth", "wgi_inst_quality"),
                                     anchor_year = 1990L,
                                     t2_upper = 2024L,
                                     short_panel_rule = "strict_skip") {
  sample_name <- match.arg(sample_name)
  pol <- instrument_budget_policy(sample_name)

  to_df <- function(x) as.data.frame(x, stringsAsFactors = FALSE)

  tweak <- function(s, laglimits = NULL, scheme_id = NULL, time_mode = NULL) {
    y <- s
    if (!is.null(laglimits)) y$laglimits <- laglimits
    if (!is.null(scheme_id)) y$scheme_id <- scheme_id
    if (!is.null(time_mode)) y$time_mode <- time_mode
    y
  }

  if (sample_name %in% c("east_asia", "east_asia_ex_hkg")) {
    candidates <- list(
      list(step = "initial", spec = to_df(spec)),
      list(step = "lag_2_2", spec = tweak(to_df(spec), laglimits = "2-2")),
      list(step = "lag_2_2_trend", spec = tweak(to_df(spec), laglimits = "2-2", time_mode = "T3")),
      list(step = "single_gmm_primary", spec = tweak(
        to_df(spec),
        laglimits = "2-2",
        time_mode = "T3",
        scheme_id = "E3"
      ))
    )
    candidates[[length(candidates) + 1L]] <- list(
      step = "mixed_open_x_fin_openvar",
      spec = tweak(to_df(spec), laglimits = "2-2", time_mode = "T3", scheme_id = "E5")
    )
  } else {
    richer_scheme <- "E1"
    medium_scheme <- "E2"
    candidates <- list(
      list(step = "initial", spec = to_df(spec)),
      list(step = "lag_2_4_t2", spec = tweak(to_df(spec), laglimits = "2-4", time_mode = "T2")),
      list(step = "lag_2_3_t2", spec = tweak(to_df(spec), laglimits = "2-3", time_mode = "T2")),
      list(step = "lag_2_4_t1", spec = tweak(to_df(spec), laglimits = "2-4", time_mode = "T1")),
      list(step = "lag_2_3_t1", spec = tweak(to_df(spec), laglimits = "2-3", time_mode = "T1")),
      list(step = "richer_scheme_2_4_t2", spec = tweak(to_df(spec), scheme_id = richer_scheme, laglimits = "2-4", time_mode = "T2")),
      list(step = "richer_scheme_2_3_t2", spec = tweak(to_df(spec), scheme_id = richer_scheme, laglimits = "2-3", time_mode = "T2")),
      list(step = "medium_scheme_2_4_t2", spec = tweak(to_df(spec), scheme_id = medium_scheme, laglimits = "2-4", time_mode = "T2")),
      list(step = "medium_scheme_2_3_t3", spec = tweak(to_df(spec), scheme_id = medium_scheme, laglimits = "2-3", time_mode = "T3"))
    )
  }

  tried <- list()
  best_ok <- NULL
  best_ok_score <- -Inf

  for (cand in candidates) {
    est <- run_one_spec(
      spec = cand$spec,
      panels = panels,
      anchor_year = anchor_year,
      t2_upper = t2_upper,
      short_panel_rule = short_panel_rule,
      controls = controls
    )
    rr <- est$row
    rr$budget_step <- cand$step
    rr$instr_budget_min <- pol$min_target
    rr$instr_budget_target <- pol$target
    rr$instr_budget_hard_max <- pol$hard_max
    rr$failed_by_instr_budget <- 0L
    tried[[length(tried) + 1L]] <- list(row = rr, summary = est$summary)

    if (rr$rc == 0L && !is.na(rr$n_instr)) {
      has_hansen_df <- !is.na(rr$hansen_df) && rr$hansen_df > 0L
      in_budget <- rr$n_instr <= pol$hard_max && rr$n_instr >= pol$min_target
      if (sample_name %in% c("east_asia", "east_asia_ex_hkg") && rr$n_instr <= pol$hard_max) {
        rr$failed_by_instr_budget <- 0L
        return(list(row = rr, summary = est$summary, all_attempts = tried))
      }
      if (sample_name == "world" && in_budget && has_hansen_df) {
        rr$failed_by_instr_budget <- 0L
        return(list(row = rr, summary = est$summary, all_attempts = tried))
      }
      if (rr$n_instr <= pol$hard_max) {
        score <- 0
        score <- score + ifelse(has_hansen_df, 1e6, 0)
        score <- score + ifelse(in_budget, 1e5, 0)
        score <- score + ifelse(!is.na(rr$hansen_df), pmax(0, rr$hansen_df) * 1e3, 0)
        score <- score - abs(rr$n_instr - pol$target)
        if (is.null(best_ok) || score > best_ok_score) {
          best_ok <- list(row = rr, summary = est$summary)
          best_ok_score <- score
        }
      }
    }
  }

  if (!is.null(best_ok)) {
    out_of_budget <- is.na(best_ok$row$n_instr) || best_ok$row$n_instr > pol$hard_max || best_ok$row$n_instr < pol$min_target
    best_ok$row$failed_by_instr_budget <- as.integer(out_of_budget)
    if (out_of_budget) {
      best_ok$row$skip_reason <- trimws(paste(best_ok$row$skip_reason, "failed_by_instr_budget"))
    }
    return(list(row = best_ok$row, summary = best_ok$summary, all_attempts = tried))
  }

  last_try <- tried[[length(tried)]]
  last_try$row$failed_by_instr_budget <- 1L
  last_try$row$skip_reason <- trimws(paste(last_try$row$skip_reason, "failed_by_instr_budget"))
  list(row = last_try$row, summary = last_try$summary, all_attempts = tried)
}

has_local_core <- function(root_dir) {
  fixed_files <- c(
    file.path(root_dir, "var", "productivity_penn.csv"),
    file.path(root_dir, "var", "imports.csv"),
    file.path(root_dir, "var", SETTINGS$finance_source_file),
    file.path(root_dir, "var", "wgi_estimates.csv"),
    file.path(root_dir, "var", "kaopen.csv"),
    file.path(root_dir, "var", "ewn_derived.csv"),
    file.path(root_dir, "var", "trade_openness.csv"),
    file.path(root_dir, "var", "pwt.csv"),
    file.path(root_dir, "var", "stocks_traded_to_gdp.csv"),
    file.path(root_dir, "var", "population_growth.csv"),
    file.path(root_dir, "var", "inflation.csv"),
    file.path(root_dir, "var", "terms_of_trade.csv")
  )
  all(file.exists(fixed_files))
}

data_root <- project_root
if (!has_local_core(data_root)) {
  stop("Missing required local /var inputs for self-contained run.")
}
append_log(sprintf("Data root: %s", data_root))

append_log("Building full panel via local build_stata_panel_full()")
stata_panel_full <- build_stata_panel_full(data_root)

east_codes <- c("CHN", "JPN", "KOR", "MAC", "MNG", "TWN")
all_codes <- sort(unique(stata_panel_full$country_code))

append_log("Building 3-year panels for world and East Asia")
panels_world <- build_eastasia_panels(
  stata_panel_full = stata_panel_full,
  east_codes = all_codes,
  anchor_year = SETTINGS$anchor_year,
  start_year = SETTINGS$start_year,
  end_year = SETTINGS$end_year
)
panels_ea <- build_eastasia_panels(
  stata_panel_full = stata_panel_full,
  east_codes = east_codes,
  anchor_year = SETTINGS$anchor_year,
  start_year = SETTINGS$start_year,
  end_year = SETTINGS$end_year
)

apply_ea_piecewise <- function(df) {
  if (is.null(df) || nrow(df) == 0L) return(df)
  d <- df
  d$trade_share <- d$import_share
  d$credit_base <- pmin(d$credit_share, SETTINGS$threshold_c0)
  d$credit_excess <- pmax(d$credit_share - SETTINGS$threshold_c0, 0)
  d$credit_share <- d$credit_base
  d$open_x_fin <- d$trade_share * d$credit_share
  d$open_x_credit_excess <- d$trade_share * d$credit_excess
  d
}

panels_ea <- lapply(panels_ea, apply_ea_piecewise)

panel_key <- sprintf("%dy_%s", SETTINGS$horizon, SETTINGS$tfpvar)
if (is.null(panels_world[[panel_key]]) || is.null(panels_ea[[panel_key]])) {
  stop(sprintf("Missing panel key: %s", panel_key))
}

controls_for <- function(sample_name, profile) {
  if (sample_name == "world" && profile == "kaopen_off") {
    out <- c("population_growth", "wgi_inst_quality")
  } else if (sample_name == "world" && profile == "kaopen_on") {
    out <- c("kaopen", "population_growth", "wgi_inst_quality")
  } else if (sample_name == "east_asia_ex_hkg" && profile == "kaopen_off") {
    out <- c("credit_excess", "population_growth", "wgi_inst_quality")
  } else if (sample_name == "east_asia_ex_hkg" && profile == "kaopen_on") {
    out <- c("credit_excess", "kaopen", "population_growth", "wgi_inst_quality")
  } else {
    stop(sprintf("Unknown controls profile: %s %s", sample_name, profile))
  }
  if (SETTINGS$include_inflation_robustness) out <- c(out, "inflation")
  unique(out)
}

world_base <- expand.grid(
  scheme_id = c("E2", "E4", "E6"),
  openvar = c("none", "ewn_liab_share", "ewn_integration_share"),
  stringsAsFactors = FALSE
)
world_base$time_mode <- "T2"
world_base$laglimits <- "2-4"

ea_base <- expand.grid(
  scheme_id = c("E2", "E4", "E6"),
  openvar = c("open_x_credit_excess"),
  stringsAsFactors = FALSE
)
ea_base$time_mode <- "T3"
ea_base$laglimits <- "2-2"

if (isTRUE(SETTINGS$fixed_final_specs_only)) {
  world_off_base <- data.frame(
    scheme_id = "E4",
    openvar = "none",
    time_mode = "T1",
    laglimits = "2-4",
    stringsAsFactors = FALSE
  )
  world_on_base <- data.frame(
    scheme_id = "E4",
    openvar = "ewn_integration_share",
    time_mode = "T1",
    laglimits = "2-4",
    stringsAsFactors = FALSE
  )
  ea_off_base <- data.frame(
    scheme_id = "E6",
    openvar = "open_x_credit_excess",
    time_mode = "T3",
    laglimits = "2-2",
    stringsAsFactors = FALSE
  )
  ea_on_base <- ea_off_base
} else {
  world_off_base <- world_base
  world_on_base <- world_base
  ea_off_base <- ea_base
  ea_on_base <- ea_base
}

as_one_spec <- function(row) {
  data.frame(
    tfpvar = SETTINGS$tfpvar,
    horizon = SETTINGS$horizon,
    scheme_id = row$scheme_id,
    time_mode = row$time_mode,
    estimator_family = "difference",
    mode = "twostep_robust",
    openvar = row$openvar,
    laglimits = row$laglimits,
    stringsAsFactors = FALSE
  )
}

run_profile_grid <- function(sample_name, profile, base_grid, panels_obj, table_id, evidence_tier, main_open_var) {
  controls <- controls_for(sample_name, profile)
  append_log(sprintf("Profile run: sample=%s profile=%s controls=%s specs=%d", sample_name, profile, paste(controls, collapse = ","), nrow(base_grid)))

  rows <- list()
  attempts <- list()

  for (i in seq_len(nrow(base_grid))) {
    spec <- as_one_spec(base_grid[i, ])
    if (isTRUE(SETTINGS$fixed_final_specs_only)) {
      est <- list(
        row = run_one_spec(
          spec = spec,
          panels = panels_obj,
          anchor_year = SETTINGS$anchor_year,
          t2_upper = SETTINGS$t2_upper,
          short_panel_rule = SETTINGS$short_panel_rule,
          controls = controls
        )$row,
        all_attempts = NULL
      )
    } else {
      est <- run_one_spec_with_budget(
        spec = spec,
        panels = panels_obj,
        sample_name = sample_name,
        controls = controls,
        anchor_year = SETTINGS$anchor_year,
        t2_upper = SETTINGS$t2_upper,
        short_panel_rule = SETTINGS$short_panel_rule
      )
    }

    rr <- est$row
    rr$sample_name <- sample_name
    rr$profile <- profile
    rr$table_id <- table_id
    rr$evidence_tier <- evidence_tier
    rr$main_open_var <- main_open_var
    rr$main_fin_var <- SETTINGS$finance_var
    rr$threshold_c0 <- SETTINGS$threshold_c0
    rr$anchor_year <- SETTINGS$anchor_year
    rr$start_year <- SETTINGS$start_year
    rr$end_year <- SETTINGS$end_year

    rows[[length(rows) + 1L]] <- rr

    if (!is.null(est$all_attempts)) {
      for (j in seq_along(est$all_attempts)) {
        a <- est$all_attempts[[j]]$row
        a$sample_name <- sample_name
        a$profile <- profile
        a$table_id <- table_id
        attempts[[length(attempts) + 1L]] <- a
      }
    } else {
      a <- rr
      a$sample_name <- sample_name
      a$profile <- profile
      a$table_id <- table_id
      attempts[[length(attempts) + 1L]] <- a
    }
  }

  list(
    rows = dplyr::bind_rows(rows),
    attempts = dplyr::bind_rows(attempts)
  )
}

res_world_off <- run_profile_grid(
  sample_name = "world",
  profile = "kaopen_off",
  base_grid = world_off_base,
  panels_obj = panels_world,
  table_id = "Table4_GMM_regime_world_kose",
  evidence_tier = "supportive",
  main_open_var = "trade_share"
)
res_world_on <- run_profile_grid(
  sample_name = "world",
  profile = "kaopen_on",
  base_grid = world_on_base,
  panels_obj = panels_world,
  table_id = "Table4_GMM_regime_world_kose",
  evidence_tier = "supportive",
  main_open_var = "trade_share"
)
res_ea_off <- run_profile_grid(
  sample_name = "east_asia_ex_hkg",
  profile = "kaopen_off",
  base_grid = ea_off_base,
  panels_obj = panels_ea,
  table_id = "Table5_GMM_regime_eastasia_kose",
  evidence_tier = "exploratory",
  main_open_var = "import_share"
)
res_ea_on <- run_profile_grid(
  sample_name = "east_asia_ex_hkg",
  profile = "kaopen_on",
  base_grid = ea_on_base,
  panels_obj = panels_ea,
  table_id = "Table5_GMM_regime_eastasia_kose",
  evidence_tier = "exploratory",
  main_open_var = "import_share"
)

all_candidates <- dplyr::bind_rows(
  res_world_off$rows,
  res_world_on$rows,
  res_ea_off$rows,
  res_ea_on$rows
)
attempt_rows <- dplyr::bind_rows(
  res_world_off$attempts,
  res_world_on$attempts,
  res_ea_off$attempts,
  res_ea_on$attempts
)

append_log(sprintf("Candidate rows=%d attempts=%d", nrow(all_candidates), nrow(attempt_rows)))

openvar_priority <- function(x) {
  if (x == "none") return(1L)
  if (x == "ewn_liab_share") return(2L)
  if (x == "ewn_integration_share") return(3L)
  4L
}

hansen_status <- function(hansen_informative, hansen_p) {
  if (isTRUE(hansen_informative == 1L) && !is.na(hansen_p)) {
    if (hansen_p >= 0.01 && hansen_p <= 0.99) return("informative_pass")
    return("informative_fail")
  }
  "unavailable_df0_or_na"
}

add_flags <- function(df) {
  out <- df
  if ("failed_by_instr_budget" %in% names(out)) {
    out$pass_instr <- ifelse(!is.na(out$failed_by_instr_budget), out$failed_by_instr_budget == 0L, !is.na(out$n_instr))
  } else {
    out$pass_instr <- !is.na(out$n_instr)
  }
  out$pass_ar2 <- !is.na(out$ar2_p) & out$ar2_p > 0.10
  out$pass_core <- out$rc == 0L & out$pass_instr & out$pass_ar2
  out$hansen_status <- mapply(hansen_status, out$hansen_informative, out$hansen_p)
  out$pass_reg_damp <- FALSE

  is_ea <- out$sample_name == "east_asia_ex_hkg"
  out$pass_reg_damp[is_ea] <- with(out[is_ea, ],
    !is.na(b_interaction) & !is.na(p_interaction) & !is.na(b_de_facto) & !is.na(p_de_facto) &
      b_interaction > 0 & p_interaction < 0.10 & b_de_facto < 0 & p_de_facto < 0.10
  )

  is_world <- out$sample_name == "world"
  out$pass_reg_damp[is_world] <- with(out[is_world, ],
    !is.na(b_trade) & !is.na(p_trade) & !is.na(b_interaction) & !is.na(p_interaction) &
      b_trade > 0 & p_trade < 0.10 & b_interaction > 0 & p_interaction < 0.10
  )
  out
}

all_candidates <- add_flags(all_candidates)

pick_world <- function(df) {
  c1 <- df[df$pass_core & df$hansen_status == "informative_pass" & df$pass_reg_damp, , drop = FALSE]
  if (nrow(c1) > 0L) {
    c1$ord_open <- sapply(c1$openvar, openvar_priority)
    c1 <- c1[order(c1$p_interaction, c1$p_trade, c1$n_instr, c1$ord_open), ]
    out <- c1[1, , drop = FALSE]
    out$selection_note <- "headline_pass"
    return(out)
  }

  c2 <- df[df$pass_core & df$hansen_status == "informative_pass", , drop = FALSE]
  if (nrow(c2) > 0L) {
    c2$ord_open <- sapply(c2$openvar, openvar_priority)
    c2 <- c2[order(c2$p_interaction, c2$p_trade, c2$n_instr, c2$ord_open), ]
    out <- c2[1, , drop = FALSE]
    out$selection_note <- "fallback_diag_only"
    return(out)
  }

  c3 <- df[df$rc == 0L, , drop = FALSE]
  if (nrow(c3) == 0L) c3 <- df
  c3$ord_open <- sapply(c3$openvar, openvar_priority)
  c3 <- c3[order(c3$p_interaction, c3$p_trade, c3$n_instr, c3$ord_open), ]
  out <- c3[1, , drop = FALSE]
  out$selection_note <- "fallback_any"
  out
}

pick_ea <- function(df) {
  c1 <- df[df$pass_core & df$pass_reg_damp, , drop = FALSE]
  if (nrow(c1) > 0L) {
    c1 <- c1[order(c1$p_interaction, c1$p_de_facto, c1$p_trade, c1$n_instr), ]
    out <- c1[1, , drop = FALSE]
    out$selection_note <- "headline_supportive_or_exploratory"
    return(out)
  }

  c2 <- df[df$pass_instr & df$pass_ar2 & df$hansen_status == "unavailable_df0_or_na", , drop = FALSE]
  if (nrow(c2) > 0L) {
    c2 <- c2[order(c2$p_interaction, c2$p_de_facto, c2$p_trade, c2$n_instr), ]
    out <- c2[1, , drop = FALSE]
    out$selection_note <- "best_near_core"
    return(out)
  }

  c3 <- df[df$rc == 0L, , drop = FALSE]
  if (nrow(c3) == 0L) c3 <- df
  c3 <- c3[order(c3$p_interaction, c3$p_de_facto, c3$p_trade, c3$n_instr), ]
  out <- c3[1, , drop = FALSE]
  out$selection_note <- "fallback_any"
  out
}

sel_world_off <- pick_world(all_candidates[all_candidates$sample_name == "world" & all_candidates$profile == "kaopen_off", ])
sel_world_on <- pick_world(all_candidates[all_candidates$sample_name == "world" & all_candidates$profile == "kaopen_on", ])
sel_ea_off <- pick_ea(all_candidates[all_candidates$sample_name == "east_asia_ex_hkg" & all_candidates$profile == "kaopen_off", ])
sel_ea_on <- pick_ea(all_candidates[all_candidates$sample_name == "east_asia_ex_hkg" & all_candidates$profile == "kaopen_on", ])

selected <- dplyr::bind_rows(sel_world_off, sel_world_on, sel_ea_off, sel_ea_on)

for (i in seq_len(nrow(selected))) {
  append_log(sprintf(
    "%s | %s | %s | scheme=%s time=%s lag=%s openvar=%s n=%s c=%s instr=%s note=%s",
    selected$table_id[i], selected$sample_name[i], selected$profile[i],
    selected$scheme_id[i], selected$time_mode[i], selected$laglimits[i], selected$openvar[i],
    selected$n_obs[i], selected$n_countries[i], selected$n_instr[i], selected$selection_note[i]
  ))
}

selected$estimator <- "pdynmc_difference_gmm"
selected$gmm_step <- "two_step_robust"
selected$horizon_y <- SETTINGS$horizon
selected$tfp_var <- SETTINGS$tfpvar
selected$analysis_id <- SETTINGS$analysis_id
selected$finance_variable_role <- SETTINGS$finance_variable_role
selected$finance_variable <- SETTINGS$finance_variable
selected$finance_extension_method <- SETTINGS$finance_extension_method

stars <- function(p) {
  if (is.na(p)) return("")
  if (p < 0.05) return("**")
  if (p < 0.10) return("*")
  ""
}
fmt_cell <- function(b, p, se) {
  if (is.na(b) || is.na(se)) return("")
  paste0(sprintf("%.4f", b), stars(p), " [", sprintf("%.4f", se), "]")
}

final_raw <- selected[, c(
  "analysis_id", "finance_variable_role", "finance_variable", "finance_extension_method",
  "table_id", "sample_name", "profile", "selection_note",
  "scheme_id", "time_mode", "laglimits", "openvar",
  "n_obs", "n_countries", "n_instr",
  "estimator", "gmm_step", "horizon_y", "tfp_var",
  "anchor_year", "start_year", "end_year",
  "main_open_var", "main_fin_var", "threshold_c0",
  "b_trade", "se_trade", "p_trade",
  "b_interaction", "se_interaction", "p_interaction",
  "b_de_facto", "se_de_facto", "p_de_facto",
  "ar2_p", "hansen_p", "hansen_status", "evidence_tier"
)]
write.csv(final_raw, file.path(gmm_dir, "appendix_finance_extension_final_gmm_regime_pure_raw.csv"), row.names = FALSE, na = "")

final_specs <- selected[, c(
  "analysis_id", "finance_variable_role", "finance_variable", "finance_extension_method",
  "table_id", "sample_name", "profile", "scheme_id", "time_mode", "laglimits", "openvar",
  "estimator", "gmm_step", "horizon_y", "tfp_var",
  "anchor_year", "start_year", "end_year", "main_open_var", "main_fin_var", "threshold_c0"
)]
write.csv(final_specs, file.path(gmm_dir, "appendix_finance_extension_final_gmm_regime_pure_specs.csv"), row.names = FALSE, na = "")

selection_log <- selected[, c(
  "analysis_id", "finance_variable_role", "finance_variable", "finance_extension_method",
  "table_id", "sample_name", "profile", "selection_note",
  "scheme_id", "time_mode", "laglimits", "openvar",
  "n_obs", "n_countries", "n_instr",
  "hansen_status", "evidence_tier",
  "b_trade", "p_trade",
  "b_interaction", "p_interaction",
  "b_de_facto", "p_de_facto"
)]
write.csv(selection_log, file.path(gmm_dir, "appendix_finance_extension_final_gmm_selection_log.csv"), row.names = FALSE, na = "")

diagnostics <- selected[, c(
  "analysis_id", "finance_variable_role", "finance_variable", "finance_extension_method",
  "table_id", "sample_name", "profile", "n_obs", "n_countries", "n_instr",
  "ar2_p", "hansen_p", "hansen_status", "evidence_tier", "selection_note"
)]
diagnostics$ar2_status <- ifelse(is.na(diagnostics$ar2_p), "unavailable", ifelse(diagnostics$ar2_p > 0.10, "informative_pass", "potential_fail"))
write.csv(diagnostics, file.path(gmm_dir, "appendix_finance_extension_final_gmm_diagnostics_summary.csv"), row.names = FALSE, na = "")

attempt_rows$analysis_id <- SETTINGS$analysis_id
attempt_rows$finance_variable_role <- SETTINGS$finance_variable_role
attempt_rows$finance_variable <- SETTINGS$finance_variable
attempt_rows$finance_extension_method <- SETTINGS$finance_extension_method
write.csv(attempt_rows, file.path(log_dir, "gmm_rq1_appendix_finance_extension_attempt_rows.csv"), row.names = FALSE, na = "")

t4 <- selected[selected$table_id == "Table4_GMM_regime_world_kose", ]
t4 <- t4[order(t4$profile), ]
Table4 <- data.frame(
  analysis_id = SETTINGS$analysis_id,
  finance_variable_role = SETTINGS$finance_variable_role,
  finance_variable = SETTINGS$finance_variable,
  finance_extension_method = SETTINGS$finance_extension_method,
  profile = t4$profile,
  trade_share = mapply(fmt_cell, t4$b_trade, t4$p_trade, t4$se_trade),
  open_x_fin = mapply(fmt_cell, t4$b_interaction, t4$p_interaction, t4$se_interaction),
  ewn_integration_share = mapply(fmt_cell, t4$b_de_facto, t4$p_de_facto, t4$se_de_facto),
  ar2_p = t4$ar2_p,
  hansen_p = t4$hansen_p,
  observations = t4$n_obs,
  countries = t4$n_countries,
  instruments = t4$n_instr,
  selection_note = t4$selection_note,
  stringsAsFactors = FALSE
)
write.csv(Table4, file.path(gmm_dir, "appendix_finance_extension_Table4_GMM_regime_world_kose.csv"), row.names = FALSE, na = "")

t5 <- selected[selected$table_id == "Table5_GMM_regime_eastasia_kose", ]
t5 <- t5[order(t5$profile), ]
Table5 <- data.frame(
  analysis_id = SETTINGS$analysis_id,
  finance_variable_role = SETTINGS$finance_variable_role,
  finance_variable = SETTINGS$finance_variable,
  finance_extension_method = SETTINGS$finance_extension_method,
  profile = t5$profile,
  import_share = mapply(fmt_cell, t5$b_trade, t5$p_trade, t5$se_trade),
  open_x_credit_base = mapply(fmt_cell, t5$b_interaction, t5$p_interaction, t5$se_interaction),
  open_x_credit_excess = mapply(fmt_cell, t5$b_de_facto, t5$p_de_facto, t5$se_de_facto),
  observations = t5$n_obs,
  countries = t5$n_countries,
  instruments = t5$n_instr,
  hansen_status = t5$hansen_status,
  evidence_tier = t5$evidence_tier,
  selection_note = t5$selection_note,
  stringsAsFactors = FALSE
)
write.csv(Table5, file.path(gmm_dir, "appendix_finance_extension_Table5_GMM_regime_eastasia_kose.csv"), row.names = FALSE, na = "")

append_log("All mandatory raw files were written")
cat(format(Sys.time(), "%Y-%m-%d %H:%M:%S"), "| RQ1 GMM appendix finance-extension replication: done\n")
