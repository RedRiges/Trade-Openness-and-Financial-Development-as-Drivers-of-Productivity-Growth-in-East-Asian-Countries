from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
VAR = ROOT / "var"
INPUT = ROOT / "Input_Data"
RAW_RESULTS = ROOT / "raw_results" / "rq3"
RAW_RESULTS.mkdir(parents=True, exist_ok=True)

BLOCK_ANCHOR = 1981
BLOCK_SIZE = 3
MAX_BLOCK_END = 2012

KLEMS_MANUFACTURING_CODES = [
    "15t16",
    "17t19",
    "20",
    "21t22",
    "23",
    "24",
    "25",
    "26",
    "27t28",
    "29",
    "30t33",
    "34t35",
    "36t37",
]

# mapping for RQ3 reimplementation
# ISIC Rev.2 (3-digit) -> Asia KLEMS grouped manufacturing code
REV2_TO_KLEMS = {
    311: "15t16",
    313: "15t16",
    314: "15t16",
    321: "17t19",
    322: "17t19",
    323: "17t19",
    324: "17t19",
    331: "20",
    341: "21t22",
    342: "21t22",
    353: "23",
    354: "23",
    351: "24",
    352: "24",
    355: "25",
    356: "25",
    361: "26",
    362: "26",
    369: "26",
    371: "27t28",
    372: "27t28",
    381: "27t28",
    382: "29",
    383: "30t33",
    385: "30t33",
    384: "34t35",
    332: "36t37",
    390: "36t37",
}

#  ISIC Rev.3.1 division sets for KLEMS grouped manufacturing codes
KLEMS_TO_REV31_DIVS = {
    "15t16": {"15", "16"},
    "17t19": {"17", "18", "19"},
    "20": {"20"},
    "21t22": {"21", "22"},
    "23": {"23"},
    "24": {"24"},
    "25": {"25"},
    "26": {"26"},
    "27t28": {"27", "28"},
    "29": {"29"},
    "30t33": {"30", "31", "32", "33"},
    "34t35": {"34", "35"},
    "36t37": {"36", "37"},
}

HEADLINE_CHECKPOINTS = {
    "A": {"coef": 0.0720, "p_cluster": 0.019, "n_obs": 52, "n_blocks": 4},
    "B": {"coef": 0.0496, "p_cluster": 0.013, "n_obs": 52, "n_blocks": 4},
    "C": {"coef": 0.0624, "p_cluster": 0.001, "n_obs": 52, "n_blocks": 4},
    "D": {"coef": 0.0232, "p_cluster": 0.479, "n_obs": 65, "n_blocks": 5},
}


MODEL_SPECS = [
    {
        "model_id": "A",
        "sample_flag": "post1999",
        "finance_term": "finance_term_private_credit",
        "include_lag": True,
        "finance_measure": "private_credit_to_gdp",
    },
    {
        "model_id": "B",
        "sample_flag": "post1999",
        "finance_term": "finance_term_bank_assets",
        "include_lag": True,
        "finance_measure": "bank_assets_to_gdp",
    },
    {
        "model_id": "C",
        "sample_flag": "post1999",
        "finance_term": "finance_term_private_credit",
        "include_lag": False,
        "finance_measure": "private_credit_to_gdp",
    },
    {
        "model_id": "D",
        "sample_flag": "post1998",
        "finance_term": "finance_term_private_credit",
        "include_lag": True,
        "finance_measure": "private_credit_to_gdp",
    },
]


def block_start_from_year(year: pd.Series) -> pd.Series:
    return BLOCK_ANCHOR + ((year - BLOCK_ANCHOR) // BLOCK_SIZE) * BLOCK_SIZE


def population_zscore(series: pd.Series) -> pd.Series:
    mean = float(series.mean())
    std_pop = float(series.std(ddof=0))
    if not np.isfinite(std_pop) or std_pop == 0.0:
        raise RuntimeError("Population standard deviation is zero or invalid in finance standardization.")
    return (series - mean) / std_pop


def load_tfp_block_panel() -> pd.DataFrame:
    tfp = pd.read_csv(VAR / "korean_tfp.csv")
    tfp = tfp[tfp["code"].isin(KLEMS_MANUFACTURING_CODES)].copy()

    year_cols = [c for c in tfp.columns if str(c).isdigit()]
    long = tfp.melt(
        id_vars=["code"],
        value_vars=year_cols,
        var_name="year",
        value_name="tfp_index",
    ).rename(columns={"code": "industry_code"})

    long["year"] = pd.to_numeric(long["year"], errors="coerce").astype("Int64")
    long["tfp_index"] = pd.to_numeric(long["tfp_index"], errors="coerce")
    long = long.dropna(subset=["year", "tfp_index"]).copy()
    long = long[long["tfp_index"] > 0].copy()
    long["year"] = long["year"].astype(int)
    long["ln_tfp"] = np.log(long["tfp_index"])

    long["block"] = block_start_from_year(long["year"])
    long["block_end"] = long["block"] + (BLOCK_SIZE - 1)
    long = long[long["block_end"] <= MAX_BLOCK_END].copy()

    start_rows = long[long["year"] == long["block"]][["industry_code", "block", "ln_tfp"]].rename(
        columns={"ln_tfp": "ln_tfp_l1"}
    )
    end_rows = long[long["year"] == long["block_end"]][["industry_code", "block", "ln_tfp"]].rename(
        columns={"ln_tfp": "ln_tfp_end"}
    )

    panel = start_rows.merge(end_rows, on=["industry_code", "block"], how="inner")
    panel["block_end"] = panel["block"] + (BLOCK_SIZE - 1)
    panel["tfp_growth"] = panel["ln_tfp_end"] - panel["ln_tfp_l1"]
    panel = panel.drop(columns=["ln_tfp_end"])
    return panel


def load_korea_wide_series(path: Path, value_name: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    row = df[df["country_code"].astype(str).str.strip().str.upper() == "KOR"].copy()
    if row.empty:
        raise RuntimeError(f"KOR row not found in {path.name}")

    year_cols = [c for c in row.columns if str(c).isdigit()]
    out = row.melt(
        id_vars=["country_name", "country_code"],
        value_vars=year_cols,
        var_name="year",
        value_name=value_name,
    )[["year", value_name]]
    out["year"] = pd.to_numeric(out["year"], errors="coerce").astype("Int64")
    out[value_name] = pd.to_numeric(out[value_name], errors="coerce")
    out = out.dropna(subset=["year"]).copy()
    out["year"] = out["year"].astype(int)
    return out


def build_finance_block_series() -> pd.DataFrame:
    private_credit = load_korea_wide_series(VAR / "private_credit_to_gdp.csv", "private_credit_to_gdp")
    bank_assets = load_korea_wide_series(
        VAR / "deposit_money_banks_assets_to_gdp.csv",
        "bank_assets_to_gdp",
    )

    finance = private_credit.merge(bank_assets, on="year", how="inner")
    finance["block"] = block_start_from_year(finance["year"])
    finance["block_end"] = finance["block"] + (BLOCK_SIZE - 1)
    finance = finance[
        (finance["year"] >= BLOCK_ANCHOR)
        & (finance["block_end"] <= MAX_BLOCK_END)
    ].copy()

    block_means = finance.groupby(["block", "block_end"], as_index=False)[
        ["private_credit_to_gdp", "bank_assets_to_gdp"]
    ].mean()
    block_means["private_credit_to_gdp_z_full"] = population_zscore(block_means["private_credit_to_gdp"])
    block_means["bank_assets_to_gdp_z_full"] = population_zscore(block_means["bank_assets_to_gdp"])
    return block_means


def build_concordance_and_extdep() -> tuple[pd.DataFrame, pd.DataFrame]:
    dep = pd.read_csv(VAR / "industry_dependency.csv")
    dep["rev2_3"] = pd.to_numeric(dep["isic"], errors="coerce").astype("Int64")
    dep = dep.dropna(subset=["rev2_3"]).copy()
    dep["rev2_3"] = dep["rev2_3"].astype(int)
    dep["ext_dep"] = pd.to_numeric(dep["ext_dep"], errors="coerce")
    dep = dep.dropna(subset=["ext_dep"]).copy()

    cross = pd.read_csv(INPUT / "ISIC correspondance" / "UN_ISIC_Rev_2-ISIC_Rev_3_1_correspondence.txt")
    cross["Rev2"] = cross["Rev2"].astype(str).str.zfill(4)
    cross["Rev31"] = cross["Rev31"].astype(str).str.zfill(4)
    cross["rev2_3"] = pd.to_numeric(cross["Rev2"].str[:3], errors="coerce").astype("Int64")
    cross["rev31_div2"] = cross["Rev31"].str[:2]
    cross = cross.dropna(subset=["rev2_3"]).copy()
    cross["rev2_3"] = cross["rev2_3"].astype(int)

    dep["industry_code"] = dep["rev2_3"].map(REV2_TO_KLEMS)
    if dep["industry_code"].isna().any():
        missing = sorted(dep.loc[dep["industry_code"].isna(), "rev2_3"].unique().tolist())
        raise RuntimeError(f"No deterministic Rev2->KLEMS mapping for codes: {missing}")

    audit_rows: list[dict] = []
    for _, row in dep.iterrows():
        rev2 = int(row["rev2_3"])
        industry_code = str(row["industry_code"])
        expected = KLEMS_TO_REV31_DIVS[industry_code]
        observed = set(cross.loc[cross["rev2_3"] == rev2, "rev31_div2"].dropna().astype(str).tolist())
        overlap = observed & expected
        if not overlap:
            raise RuntimeError(
                f"Concordance overlap check failed for Rev2 code {rev2} mapped to {industry_code}."
            )

        candidates = sorted(
            [k for k, divisions in KLEMS_TO_REV31_DIVS.items() if observed & divisions]
        )
        confidence = "high" if (len(overlap) >= 2 or len(observed) <= 3) else "medium"

        audit_rows.append(
            {
                "rev2_3": rev2,
                "industry": str(row["industry"]),
                "ext_dep": float(row["ext_dep"]),
                "industry_code": industry_code,
                "observed_rev31_divisions": "|".join(sorted(observed)),
                "expected_klems_rev31_divisions": "|".join(sorted(expected)),
                "overlap_rev31_divisions": "|".join(sorted(overlap)),
                "candidate_klems_by_overlap": "|".join(candidates),
                "overlap_valid": 1,
                "confidence_flag": confidence,
            }
        )

    concordance = pd.DataFrame(audit_rows).sort_values(["industry_code", "rev2_3"]).reset_index(drop=True)
    extdep_agg = (
        concordance.groupby("industry_code", as_index=False)["ext_dep"]
        .mean()
        .sort_values("industry_code")
        .reset_index(drop=True)
    )
    return concordance, extdep_agg


def build_rq3_panel() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tfp_panel = load_tfp_block_panel()
    finance_block = build_finance_block_series()
    concordance, extdep = build_concordance_and_extdep()

    panel = (
        tfp_panel.merge(extdep, on="industry_code", how="inner")
        .merge(
            finance_block[
                [
                    "block",
                    "block_end",
                    "private_credit_to_gdp",
                    "bank_assets_to_gdp",
                    "private_credit_to_gdp_z_full",
                    "bank_assets_to_gdp_z_full",
                ]
            ],
            on=["block", "block_end"],
            how="left",
        )
        .sort_values(["industry_code", "block"])
        .reset_index(drop=True)
    )

    panel["finance_term_private_credit"] = panel["ext_dep"] * panel["private_credit_to_gdp_z_full"]
    panel["finance_term_bank_assets"] = panel["ext_dep"] * panel["bank_assets_to_gdp_z_full"]
    panel["post1999"] = (panel["block_end"] >= 1999).astype(int)
    panel["post1998"] = (panel["block_end"] >= 1998).astype(int)

    # Protocol checkpoints for sample support
    if int(panel["industry_code"].nunique()) != 13:
        raise RuntimeError("RQ3 panel must contain 13 industries.")

    post1999 = panel[panel["post1999"] == 1]
    post1998 = panel[panel["post1998"] == 1]
    if not (
        int(post1999.shape[0]) == 52
        and int(post1999["industry_code"].nunique()) == 13
        and sorted(post1999["block"].unique().tolist()) == [1999, 2002, 2005, 2008]
    ):
        raise RuntimeError("Post-1999 sample does not match expected 13x4 structure.")
    if not (
        int(post1998.shape[0]) == 65
        and int(post1998["industry_code"].nunique()) == 13
        and sorted(post1998["block"].unique().tolist()) == [1996, 1999, 2002, 2005, 2008]
    ):
        raise RuntimeError("Post-1998 sample does not match expected 13x5 structure.")

    return panel, concordance, extdep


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


def fit_fe(df: pd.DataFrame, regressors: list[str], inference_type: str) -> dict:
    use = df[["industry_code", "block", "tfp_growth"] + regressors].dropna().copy()
    use = use.sort_values(["industry_code", "block"]).copy()

    industry_list = sorted(use["industry_code"].unique().tolist())
    block_list = sorted(use["block"].unique().tolist())

    industry_cat = pd.Categorical(use["industry_code"], categories=industry_list)
    block_cat = pd.Categorical(use["block"], categories=block_list)
    industry_dummies = pd.get_dummies(industry_cat, prefix="fe_industry", drop_first=True, dtype=float)
    block_dummies = pd.get_dummies(block_cat, prefix="fe_block", drop_first=True, dtype=float)
    industry_dummies.index = use.index
    block_dummies.index = use.index
    use = pd.concat([use, industry_dummies, block_dummies], axis=1)

    col_order = ["const"] + regressors + industry_dummies.columns.tolist() + block_dummies.columns.tolist()
    use["const"] = 1.0
    mat = use[col_order].astype(float)
    y_vec = use["tfp_growth"].astype(float)
    finite_mask = np.isfinite(mat.to_numpy()).all(axis=1) & np.isfinite(y_vec.to_numpy())
    use = use.loc[finite_mask].copy()

    X = use[col_order].to_numpy(dtype=float)
    y = use["tfp_growth"].to_numpy(dtype=float)
    groups = use["industry_code"].to_numpy()

    try:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
    except np.linalg.LinAlgError:
        beta = np.linalg.pinv(X) @ y
    resid = y - X @ beta

    if inference_type == "industry_cluster":
        cov = _cluster_cov(X, resid, groups)
    elif inference_type == "panel_hac":
        cov = _panel_hac_cov(X, resid, groups, maxlags=1)
    else:
        raise ValueError(f"Unsupported inference_type: {inference_type}")

    se = np.sqrt(np.clip(np.diag(cov), 0, np.inf))
    t = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    p = np.array([erfc(abs(v) / sqrt(2.0)) if np.isfinite(v) else np.nan for v in t])

    return {
        "coef_map": dict(zip(col_order, beta)),
        "se_map": dict(zip(col_order, se)),
        "p_map": dict(zip(col_order, p)),
        "n_obs": int(use.shape[0]),
        "n_industries": int(use["industry_code"].nunique()),
        "n_blocks": int(use["block"].nunique()),
        "block_starts": "|".join(str(int(v)) for v in sorted(use["block"].unique().tolist())),
    }


def run_rq3_models(panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for spec in MODEL_SPECS:
        if spec["sample_flag"] == "post1999":
            sample = panel[panel["post1999"] == 1].copy()
        elif spec["sample_flag"] == "post1998":
            sample = panel[panel["post1998"] == 1].copy()
        else:
            raise ValueError(f"Unknown sample flag: {spec['sample_flag']}")

        regressors = [spec["finance_term"]]
        if spec["include_lag"]:
            regressors.append("ln_tfp_l1")

        for inference_type in ["industry_cluster", "panel_hac"]:
            fit = fit_fe(sample, regressors=regressors, inference_type=inference_type)
            for term in regressors:
                rows.append(
                    {
                        "analysis_id": "rq3_finance_mechanism",
                        "model_id": spec["model_id"],
                        "sample_flag": spec["sample_flag"],
                        "finance_measure": spec["finance_measure"],
                        "include_ln_tfp_l1": int(spec["include_lag"]),
                        "inference_type": inference_type,
                        "term": term,
                        "term_role": "finance_mechanism" if term == spec["finance_term"] else "lag_control",
                        "is_headline_term": int(term == spec["finance_term"]),
                        "coef": float(fit["coef_map"][term]),
                        "se": float(fit["se_map"][term]),
                        "p_value": float(fit["p_map"][term]),
                        "n_obs": int(fit["n_obs"]),
                        "n_industries": int(fit["n_industries"]),
                        "n_blocks": int(fit["n_blocks"]),
                        "block_starts": fit["block_starts"],
                    }
                )

    out = (
        pd.DataFrame(rows)
        .sort_values(["model_id", "inference_type", "term_role", "term"])
        .reset_index(drop=True)
    )
    return out


def build_checkpoint(results: pd.DataFrame) -> pd.DataFrame:
    cluster = results[
        (results["inference_type"] == "industry_cluster")
        & (results["is_headline_term"] == 1)
    ].copy()
    cluster = cluster.sort_values("model_id").reset_index(drop=True)

    cluster["expected_coef"] = cluster["model_id"].map({k: v["coef"] for k, v in HEADLINE_CHECKPOINTS.items()})
    cluster["expected_p_cluster"] = cluster["model_id"].map(
        {k: v["p_cluster"] for k, v in HEADLINE_CHECKPOINTS.items()}
    )
    cluster["expected_n_obs"] = cluster["model_id"].map({k: v["n_obs"] for k, v in HEADLINE_CHECKPOINTS.items()})
    cluster["expected_n_blocks"] = cluster["model_id"].map(
        {k: v["n_blocks"] for k, v in HEADLINE_CHECKPOINTS.items()}
    )

    cluster["abs_diff_coef"] = (cluster["coef"] - cluster["expected_coef"]).abs()
    cluster["abs_diff_p_cluster"] = (cluster["p_value"] - cluster["expected_p_cluster"]).abs()
    cluster["n_obs_match_expected"] = (cluster["n_obs"] == cluster["expected_n_obs"]).astype(int)
    cluster["n_blocks_match_expected"] = (cluster["n_blocks"] == cluster["expected_n_blocks"]).astype(int)
    cluster["coef_sign_positive"] = (cluster["coef"] > 0).astype(int)
    return cluster


def build_hac_significance_check(results: pd.DataFrame) -> pd.DataFrame:
    subset = results[
        (results["inference_type"] == "panel_hac")
        & (results["is_headline_term"] == 1)
    ].copy()
    subset["is_significant_5pct"] = (subset["p_value"] < 0.05).astype(int)
    subset["is_positive"] = (subset["coef"] > 0).astype(int)
    return subset.sort_values("model_id").reset_index(drop=True)


def main() -> None:
    panel, concordance, extdep = build_rq3_panel()
    model_results = run_rq3_models(panel)
    checkpoint = build_checkpoint(model_results)
    hac_check = build_hac_significance_check(model_results)

    panel.to_csv(RAW_RESULTS / "rq3_prepared_panel.csv", index=False, encoding="utf-8")
    concordance.to_csv(RAW_RESULTS / "rq3_concordance_audit.csv", index=False, encoding="utf-8")
    extdep.to_csv(RAW_RESULTS / "rq3_extdep_by_industry.csv", index=False, encoding="utf-8")
    model_results.to_csv(RAW_RESULTS / "rq3_model_results_long.csv", index=False, encoding="utf-8")
    model_results.to_csv(RAW_RESULTS / "rq3_model_results.csv", index=False, encoding="utf-8")
    checkpoint.to_csv(RAW_RESULTS / "rq3_replication_checkpoint.csv", index=False, encoding="utf-8")
    hac_check.to_csv(RAW_RESULTS / "rq3_hac_significance_check.csv", index=False, encoding="utf-8")

    print(f"Wrote RQ3 outputs to {RAW_RESULTS}")


if __name__ == "__main__":
    main()
