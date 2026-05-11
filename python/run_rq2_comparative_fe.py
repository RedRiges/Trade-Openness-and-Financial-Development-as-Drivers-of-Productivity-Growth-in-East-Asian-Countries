from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from run_rq1_fe import build_horizon_panel, build_master_panel


ROOT = Path(__file__).resolve().parents[1]
RAW_RESULTS = ROOT / "raw_results" / "rq2"
RAW_RESULTS.mkdir(parents=True, exist_ok=True)

YEAR_MIN = 1991
YEAR_MAX = 2023

INTERMEDIATE_CODES = ["KOR", "JPN", "TWN", "CHN"]
CORE_CODES = ["KOR", "JPN", "TWN"]
BROAD_EAST_ASIA_CODES = ["KOR", "JPN", "TWN", "CHN", "HKG", "MAC", "MNG"]

OUTCOMES = ["tfp_growth_rtfpna", "tfp_growth_tfp_cd"]
INFERENCES = ["panel_hac", "country_cluster"]

MODEL_CONTROLS = {
    "A": [],
    "B": ["population_growth", "wgi_inst_quality"],
    "C": ["population_growth", "wgi_inst_quality", "openness_main_import", "finance_main_credit"],
}
NON_FE_CONTROL_TERMS = [
    "population_growth",
    "wgi_inst_quality",
    "openness_main_import",
    "finance_main_credit",
]

# estimation term for the Korea interaction
INTERACTION_TERM = "post_crisis_kor_interaction"


INTERACTION_LABEL = "post_crisis_kor_interaction"

FILE_MAIN_SPEC = "comparative_fe_main_abc_spec.csv"
FILE_TIMING_SPEC = "comparative_fe_timing_robustness_ab_spec.csv"
FILE_EVENT_STUDY_SPEC = "comparative_fe_event_study_binned_spec.csv"
FILE_PRE1999_SPEC = "comparative_fe_pre1999_comparability_spec.csv"
FILE_CHECKPOINT_SPEC = "comparative_fe_replication_checkpoint_headline_spec.csv"


TIMING_BASELINE = {"timing_id": "post_ge_1999", "post_start_year": 1999, "years_dropped": ()}
TIMING_ROBUSTNESS = [
    {"timing_id": "post_ge_1999", "post_start_year": 1999, "years_dropped": ()},
    {"timing_id": "post_ge_2000", "post_start_year": 2000, "years_dropped": ()},
    {"timing_id": "post_ge_1999_drop_1997_1998", "post_start_year": 1999, "years_dropped": (1997, 1998)},
]

EVENT_BINS = [
    ("pre1", 1990, 1993),
    ("pre2", 1994, 1996),
    ("transition", 1997, 1998),
    ("post1", 1999, 2001),
    ("post2", 2002, 2007),
    ("post3", 2008, 2014),
    ("post4", 2015, 2023),
]
EVENT_OMITTED = "transition"


def _panel_hac_cov(X: np.ndarray, resid: np.ndarray, groups: np.ndarray, maxlags: int = 1) -> np.ndarray:
    xtx_inv = np.linalg.pinv(X.T @ X)
    s = np.zeros((X.shape[1], X.shape[1]), dtype=float)

    for g in np.unique(groups):
        mask = groups == g
        xg = X[mask]
        ug = resid[mask]
        zu = xg * ug[:, None]
        s += zu.T @ zu
        for lag in range(1, maxlags + 1):
            if zu.shape[0] <= lag:
                continue
            w = 1.0 - lag / (maxlags + 1.0)
            gamma = zu[lag:].T @ zu[:-lag]
            s += w * (gamma + gamma.T)

    cov = xtx_inv @ s @ xtx_inv
    n = X.shape[0]
    k = X.shape[1]
    if n > k:
        cov *= n / (n - k)
    return cov


def _cluster_cov(X: np.ndarray, resid: np.ndarray, groups: np.ndarray) -> np.ndarray:
    xtx_inv = np.linalg.pinv(X.T @ X)
    s = np.zeros((X.shape[1], X.shape[1]), dtype=float)

    for g in np.unique(groups):
        mask = groups == g
        xg = X[mask]
        ug = resid[mask]
        zg = xg.T @ ug
        s += np.outer(zg, zg)

    cov = xtx_inv @ s @ xtx_inv
    n = X.shape[0]
    k = X.shape[1]
    g = len(np.unique(groups))
    if g > 1 and n > k:
        cov *= (g / (g - 1.0)) * ((n - 1.0) / (n - k))
    return cov


def event_bin_for_year(year: int) -> str | None:
    for name, y0, y1 in EVENT_BINS:
        if y0 <= int(year) <= y1:
            return name
    return None


def prepare_panel() -> pd.DataFrame:
    master = build_master_panel()

    rtfp = (
        build_horizon_panel(master, dep_var="rtfpna", horizon_y=1)[
            [
                "country_code",
                "country_name",
                "year",
                "tfp_growth",
                "population_growth",
                "wgi_inst_quality",
                "import_share",
                "credit_share",
            ]
        ]
        .rename(
            columns={
                "tfp_growth": "tfp_growth_rtfpna",
                "import_share": "openness_main_import",
                "credit_share": "finance_main_credit",
            }
        )
        .copy()
    )
    tfpcd = (
        build_horizon_panel(master, dep_var="tfp_cd", horizon_y=1)[
            ["country_code", "year", "tfp_growth"]
        ]
        .rename(columns={"tfp_growth": "tfp_growth_tfp_cd"})
        .copy()
    )

    panel = rtfp.merge(tfpcd, on=["country_code", "year"], how="left")
    panel = panel[(panel["year"] >= YEAR_MIN) & (panel["year"] <= YEAR_MAX)].copy()
    panel["country_code"] = panel["country_code"].astype(str).str.strip().str.upper()
    panel["korea_dummy"] = (panel["country_code"] == "KOR").astype(int)

    cols = [
        "country_code",
        "country_name",
        "year",
        "korea_dummy",
        "tfp_growth_rtfpna",
        "tfp_growth_tfp_cd",
        "population_growth",
        "wgi_inst_quality",
        "openness_main_import",
        "finance_main_credit",
    ]
    panel = panel[cols].sort_values(["country_code", "year"]).reset_index(drop=True)
    return panel


def apply_timing(df: pd.DataFrame, timing: dict) -> pd.DataFrame:
    out = df.copy()
    if timing["years_dropped"]:
        out = out[~out["year"].isin(timing["years_dropped"])].copy()
    out["post_dummy"] = (out["year"] >= timing["post_start_year"]).astype(int)
    out[INTERACTION_TERM] = out["korea_dummy"] * out["post_dummy"]
    return out


def restrict_common_sample(df: pd.DataFrame, outcome_col: str, controls: list[str]) -> pd.DataFrame:
    need = [outcome_col, INTERACTION_TERM] + controls
    out = df.dropna(subset=need).copy()
    return out


def fit_fe(df: pd.DataFrame, outcome_col: str, regressors: list[str], inference_type: str) -> dict:
    use = df[["country_code", "year", outcome_col] + regressors].dropna().copy()
    use = use.sort_values(["country_code", "year"]).copy()

    country_list = sorted(use["country_code"].unique().tolist())
    year_list = sorted(use["year"].unique().tolist())

    country_cat = pd.Categorical(use["country_code"], categories=country_list)
    year_cat = pd.Categorical(use["year"], categories=year_list)
    country_dummies = pd.get_dummies(country_cat, prefix="fe_country", drop_first=True, dtype=float)
    year_dummies = pd.get_dummies(year_cat, prefix="fe_year", drop_first=True, dtype=float)
    country_dummies.index = use.index
    year_dummies.index = use.index
    use = pd.concat([use, country_dummies, year_dummies], axis=1)

    col_order = ["const"] + regressors + country_dummies.columns.tolist() + year_dummies.columns.tolist()
    use["const"] = 1.0
    mat = use[col_order].astype(float)
    y_vec = use[outcome_col].astype(float)
    finite_mask = np.isfinite(mat.to_numpy()).all(axis=1) & np.isfinite(y_vec.to_numpy())
    use = use.loc[finite_mask].copy()

    X = use[col_order].to_numpy(dtype=float)
    y = use[outcome_col].to_numpy(dtype=float)
    groups = use["country_code"].to_numpy()

    try:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
    except np.linalg.LinAlgError:
        beta = np.linalg.pinv(X) @ y
    resid = y - X @ beta

    if inference_type == "panel_hac":
        cov = _panel_hac_cov(X, resid, groups, maxlags=1)
    elif inference_type == "country_cluster":
        cov = _cluster_cov(X, resid, groups)
    else:
        raise ValueError(f"Unsupported inference_type: {inference_type}")

    se = np.sqrt(np.clip(np.diag(cov), 0, np.inf))
    t = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    p = np.array([erfc(abs(v) / sqrt(2.0)) if np.isfinite(v) else np.nan for v in t])

    ssr = float(np.sum(resid**2))
    y_mean = float(np.mean(y)) if y.size else np.nan
    sst = float(np.sum((y - y_mean) ** 2)) if y.size else np.nan
    if np.isfinite(sst) and sst > 0:
        r_squared = 1.0 - ssr / sst
    else:
        r_squared = np.nan
    n = X.shape[0]
    k = X.shape[1]
    if np.isfinite(sst) and sst > 0 and n > 1 and n > k:
        adj_r_squared = 1.0 - (ssr / (n - k)) / (sst / (n - 1))
    else:
        adj_r_squared = np.nan

    return {
        "coef_map": dict(zip(col_order, beta)),
        "se_map": dict(zip(col_order, se)),
        "p_map": dict(zip(col_order, p)),
        "n_obs": int(use.shape[0]),
        "n_countries": int(use["country_code"].nunique()),
        "n_years": int(use["year"].nunique()),
        "r_squared": float(r_squared) if np.isfinite(r_squared) else np.nan,
        "adj_r_squared": float(adj_r_squared) if np.isfinite(adj_r_squared) else np.nan,
    }


def _get_term_stat(term: str, fmap: dict[str, float]) -> float:
    value = fmap.get(term)
    return float(value) if value is not None else float("nan")


def run_model_rows(
    df: pd.DataFrame,
    group_id: str,
    base_group_id: str,
    outcome_col: str,
    timing: dict,
    inference_type: str,
    model_ids: list[str],
    sample_lock_controls: list[str],
) -> list[dict]:
    common = restrict_common_sample(df, outcome_col, sample_lock_controls)
    rows: list[dict] = []

    for model_id in model_ids:
        regs = [INTERACTION_TERM] + MODEL_CONTROLS[model_id]
        fit = fit_fe(common, outcome_col, regs, inference_type)
        row = {
            "analysis_id": "rq2_comparative_fe",
            "model_id": model_id,
            "group_id": group_id,
            "base_group_id": base_group_id,
            "outcome_id": outcome_col,
            "inference_type": inference_type,
            "se_type": inference_type,
            "timing_id": timing["timing_id"],
            "post_start_year": timing["post_start_year"],
            "years_dropped": "|".join(str(y) for y in timing["years_dropped"]),
            "sample_lock_id": (
                "model_c_complete_cases"
                if sample_lock_controls == MODEL_CONTROLS["C"]
                else "model_b_complete_cases"
            ),
            f"b_{INTERACTION_LABEL}": float(fit["coef_map"][INTERACTION_TERM]),
            f"se_{INTERACTION_LABEL}": float(fit["se_map"][INTERACTION_TERM]),
            f"p_{INTERACTION_LABEL}": float(fit["p_map"][INTERACTION_TERM]),
            "n_obs": int(fit["n_obs"]),
            "n_countries": int(fit["n_countries"]),
            "n_years": int(fit["n_years"]),
            "r_squared": float(fit["r_squared"]) if pd.notna(fit["r_squared"]) else np.nan,
            "adj_r_squared": float(fit["adj_r_squared"]) if pd.notna(fit["adj_r_squared"]) else np.nan,
        }
        for term in NON_FE_CONTROL_TERMS:
            row[f"b_{term}"] = _get_term_stat(term, fit["coef_map"])
            row[f"se_{term}"] = _get_term_stat(term, fit["se_map"])
            row[f"p_{term}"] = _get_term_stat(term, fit["p_map"])
        rows.append(row)
    return rows


def build_main_abc(panel: pd.DataFrame) -> pd.DataFrame:
    groups = [
        ("intermediate_peers", "intermediate_peers", INTERMEDIATE_CODES),
        ("core_peers", "core_peers", CORE_CODES),
        ("broad_east_asia", "broad_east_asia", BROAD_EAST_ASIA_CODES),
    ]
    rows: list[dict] = []

    for group_id, base_group_id, codes in groups:
        subset = panel[panel["country_code"].isin(codes)].copy()
        timed = apply_timing(subset, TIMING_BASELINE)
        for outcome_col in OUTCOMES:
            for inference_type in INFERENCES:
                rows.extend(
                    run_model_rows(
                        timed,
                        group_id=group_id,
                        base_group_id=base_group_id,
                        outcome_col=outcome_col,
                        timing=TIMING_BASELINE,
                        inference_type=inference_type,
                        model_ids=["A", "B", "C"],
                        sample_lock_controls=MODEL_CONTROLS["C"],
                    )
                )

    out = pd.DataFrame(rows).sort_values(
        ["group_id", "outcome_id", "inference_type", "model_id"]
    )
    return out.reset_index(drop=True)


def build_timing_robustness_ab(panel: pd.DataFrame) -> pd.DataFrame:
    subset = panel[panel["country_code"].isin(INTERMEDIATE_CODES)].copy()
    rows: list[dict] = []

    for timing in TIMING_ROBUSTNESS:
        timed = apply_timing(subset, timing)
        for outcome_col in OUTCOMES:
            for inference_type in INFERENCES:
                rows.extend(
                    run_model_rows(
                        timed,
                        group_id="intermediate_peers",
                        base_group_id="intermediate_peers",
                        outcome_col=outcome_col,
                        timing=timing,
                        inference_type=inference_type,
                        model_ids=["A", "B"],
                        sample_lock_controls=MODEL_CONTROLS["B"],
                    )
                )

    out = pd.DataFrame(rows).sort_values(
        ["timing_id", "outcome_id", "inference_type", "model_id"]
    )
    return out.reset_index(drop=True)


def build_event_study_spec(panel: pd.DataFrame) -> pd.DataFrame:
    subset = panel[panel["country_code"].isin(INTERMEDIATE_CODES)].copy()
    subset = subset[(subset["year"] >= YEAR_MIN) & (subset["year"] <= YEAR_MAX)].copy()
    subset["event_bin"] = subset["year"].apply(event_bin_for_year)
    subset = subset[subset["event_bin"].notna()].copy()

    active_bins = [b for (b, _, _) in EVENT_BINS if b != EVENT_OMITTED]
    reg_cols = []
    for b in active_bins:
        col = f"korea_x_{b}"
        subset[col] = ((subset["event_bin"] == b).astype(int) * subset["korea_dummy"]).astype(float)
        reg_cols.append(col)

    rows: list[dict] = []
    for outcome_col in OUTCOMES:
        use = subset.dropna(subset=[outcome_col]).copy()
        for inference_type in INFERENCES:
            fit = fit_fe(use, outcome_col, reg_cols, inference_type)
            for b in active_bins:
                term = f"korea_x_{b}"
                rows.append(
                    {
                        "analysis_id": "rq2_event_study",
                        "model_id": "event_study_binned",
                        "group_id": "intermediate_peers",
                        "base_group_id": "intermediate_peers",
                        "outcome_id": outcome_col,
                        "inference_type": inference_type,
                        "se_type": inference_type,
                        "timing_id": "event_bins_with_transition_omitted",
                        "post_start_year": 1999,
                        "years_dropped": "",
                        "sample_lock_id": "outcome_nonmissing_only",
                        "omitted_bin": EVENT_OMITTED,
                        "term": term,
                        "b": float(fit["coef_map"][term]),
                        "se": float(fit["se_map"][term]),
                        "p": float(fit["p_map"][term]),
                        "n_obs": int(fit["n_obs"]),
                        "n_countries": int(fit["n_countries"]),
                        "n_years": int(fit["n_years"]),
                        "r_squared": float(fit["r_squared"]) if pd.notna(fit["r_squared"]) else np.nan,
                        "adj_r_squared": float(fit["adj_r_squared"]) if pd.notna(fit["adj_r_squared"]) else np.nan,
                    }
                )

    out_long = pd.DataFrame(rows)
    idx_cols = [
        "analysis_id",
        "model_id",
        "group_id",
        "base_group_id",
        "outcome_id",
        "inference_type",
        "se_type",
        "timing_id",
        "post_start_year",
        "years_dropped",
        "sample_lock_id",
        "omitted_bin",
        "n_obs",
        "n_countries",
        "n_years",
        "r_squared",
        "adj_r_squared",
    ]
    wide = out_long.pivot_table(
        index=idx_cols,
        columns="term",
        values=["b", "se", "p"],
        aggfunc="first",
    )
    wide.columns = [
        f"b_{term}" if stat == "b" else f"se_{term}" if stat == "se" else f"p_{term}"
        for stat, term in wide.columns
    ]
    wide = wide.reset_index()
    wide = wide.sort_values(["outcome_id", "inference_type"]).reset_index(drop=True)
    return wide


def build_pre1999_comparability_spec(panel: pd.DataFrame) -> pd.DataFrame:
    subset = panel[
        panel["country_code"].isin(INTERMEDIATE_CODES) & (panel["year"] >= 1991) & (panel["year"] <= 1998)
    ].copy()
    vars_used = [
        "tfp_growth_rtfpna",
        "tfp_growth_tfp_cd",
        "population_growth",
        "wgi_inst_quality",
        "openness_main_import",
        "finance_main_credit",
    ]

    rows: list[dict] = []
    for var in vars_used:
        means = subset.groupby("country_code")[var].mean()
        counts = subset.groupby("country_code")[var].count()
        korea_mean = float(means.get("KOR", np.nan))

        for code in INTERMEDIATE_CODES:
            country_mean = float(means.get(code, np.nan))
            diff_vs_korea = country_mean - korea_mean if np.isfinite(country_mean) and np.isfinite(korea_mean) else np.nan
            rows.append(
                {
                    "analysis_id": "rq2_pre1999_comparability",
                    "model_id": "pre1999_country_means",
                    "group_id": "intermediate_peers",
                    "base_group_id": "intermediate_peers",
                    "outcome_id": var,
                    "inference_type": "descriptive",
                    "se_type": "descriptive",
                    "timing_id": "pre1999",
                    "post_start_year": 1999,
                    "years_dropped": "",
                    "sample_lock_id": "not_applicable",
                    "country_code": code,
                    "country_mean": country_mean,
                    "korea_mean": korea_mean,
                    "diff_vs_korea": diff_vs_korea,
                    "b_diff_vs_korea": diff_vs_korea,
                    "se_diff_vs_korea": np.nan,
                    "p_diff_vs_korea": np.nan,
                    "n_obs": int(counts.get(code, 0)),
                    "n_countries": int(subset["country_code"].nunique()),
                    "n_years": int(subset["year"].nunique()),
                    "r_squared": np.nan,
                    "adj_r_squared": np.nan,
                }
            )

    out = pd.DataFrame(rows).sort_values(["outcome_id", "country_code"])
    return out.reset_index(drop=True)


def build_headline_checkpoint_spec(main_abc_spec: pd.DataFrame) -> pd.DataFrame:
    mask = (
        (main_abc_spec["group_id"] == "intermediate_peers")
        & (main_abc_spec["outcome_id"] == "tfp_growth_rtfpna")
        & (main_abc_spec["inference_type"] == "panel_hac")
        & (main_abc_spec["timing_id"] == "post_ge_1999")
        & (main_abc_spec["model_id"].isin(["A", "B", "C"]))
    )
    out = main_abc_spec[mask].copy()

    expected = {"A": 0.0097, "B": 0.0095, "C": 0.0212}
    out[f"expected_b_{INTERACTION_LABEL}"] = out["model_id"].map(expected).astype(float)
    out["abs_diff_from_expected"] = (out[f"b_{INTERACTION_LABEL}"] - out[f"expected_b_{INTERACTION_LABEL}"]).abs()
    out["expected_n_obs"] = 126
    out["expected_n_countries"] = 4
    out["expected_n_years"] = 33
    out["obs_match_expected"] = (out["n_obs"] == 126).astype(int)
    out["countries_match_expected"] = (out["n_countries"] == 4).astype(int)
    out["years_match_expected"] = (out["n_years"] == 33).astype(int)

    out = out.sort_values("model_id").reset_index(drop=True)
    return out


def main() -> None:
    panel = prepare_panel()
    panel.to_csv(RAW_RESULTS / "rq2_prepared_panel.csv", index=False, encoding="utf-8")

    main_abc_spec = build_main_abc(panel)
    timing_ab_spec = build_timing_robustness_ab(panel)
    event_study_spec = build_event_study_spec(panel)
    pre1999_spec = build_pre1999_comparability_spec(panel)
    checkpoint_spec = build_headline_checkpoint_spec(main_abc_spec)

    main_abc_spec.to_csv(RAW_RESULTS / FILE_MAIN_SPEC, index=False, encoding="utf-8")
    timing_ab_spec.to_csv(RAW_RESULTS / FILE_TIMING_SPEC, index=False, encoding="utf-8")
    event_study_spec.to_csv(RAW_RESULTS / FILE_EVENT_STUDY_SPEC, index=False, encoding="utf-8")
    pre1999_spec.to_csv(RAW_RESULTS / FILE_PRE1999_SPEC, index=False, encoding="utf-8")
    checkpoint_spec.to_csv(RAW_RESULTS / FILE_CHECKPOINT_SPEC, index=False, encoding="utf-8")

    print(f"Wrote RQ2 raw outputs to {RAW_RESULTS}")


if __name__ == "__main__":
    main()
