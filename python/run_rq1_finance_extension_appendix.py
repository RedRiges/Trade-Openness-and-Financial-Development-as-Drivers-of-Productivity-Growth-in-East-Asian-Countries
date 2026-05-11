from pathlib import Path

import numpy as np
import pandas as pd

import run_rq1_fe as rq1


ROOT = Path(__file__).resolve().parents[1]
VAR = ROOT / "var"
RAW_RESULTS = ROOT / "raw_results" / "rq1"
FINANCE_EXTENSION = VAR / "private_credit_to_gdp_appendix_wdi_extended.csv"

OUT_PREFIX = "appendix_finance_extension"


def build_master_panel_with_finance(finance_path: Path) -> pd.DataFrame:
    tfp = rq1.load_pwt_tfp_panel()

    imports = rq1.wide_to_long(VAR / "imports.csv", "import_share")
    trade = rq1.wide_to_long(VAR / "trade_openness.csv", "trade_share")
    credit = rq1.wide_to_long(finance_path, "credit_share")
    pop = rq1.wide_to_long(VAR / "population_growth.csv", "population_growth")
    inflation = rq1.wide_to_long(VAR / "inflation.csv", "inflation")

    kaopen = pd.read_csv(VAR / "kaopen.csv")
    kaopen["country_code"] = kaopen["country_code"].astype(str).str.strip().str.upper()
    kaopen["year"] = pd.to_numeric(kaopen["year"], errors="coerce").astype("Int64")
    kaopen["kaopen"] = pd.to_numeric(kaopen["kaopen"], errors="coerce")
    kaopen["ka_open"] = pd.to_numeric(kaopen["ka_open"], errors="coerce")
    kaopen = kaopen.dropna(subset=["year"]).copy()
    kaopen["year"] = kaopen["year"].astype(int)
    kaopen["kaopen_used"] = kaopen["kaopen"].where(kaopen["kaopen"].notna(), kaopen["ka_open"])
    kaopen = kaopen[["country_code", "year", "kaopen_used"]].drop_duplicates()

    wgi = rq1.load_wgi_inst_quality()

    panel = (
        tfp.merge(imports[["country_code", "year", "import_share"]], on=["country_code", "year"], how="left")
        .merge(trade[["country_code", "year", "trade_share"]], on=["country_code", "year"], how="left")
        .merge(credit[["country_code", "year", "credit_share"]], on=["country_code", "year"], how="left")
        .merge(pop[["country_code", "year", "population_growth"]], on=["country_code", "year"], how="left")
        .merge(inflation[["country_code", "year", "inflation"]], on=["country_code", "year"], how="left")
        .merge(kaopen, on=["country_code", "year"], how="left")
        .merge(wgi, on=["country_code", "year"], how="left")
    )

    panel = panel[panel["country_code"].str.fullmatch(r"[A-Z]{3}", na=False)].copy()
    panel = panel[(panel["year"] >= 1990) & (panel["year"] <= 2023)].copy()

    for c in ["import_share", "trade_share", "credit_share"]:
        panel[c] = panel[c] / 100.0

    panel = panel.sort_values(["country_code", "year"]).copy()
    panel["wgi_inst_quality"] = panel.groupby("country_code")["wgi_inst_quality"].transform(
        lambda s: s.ffill().bfill()
    )
    return panel


def add_appendix_metadata(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.insert(0, "analysis_id", "rq1_finance_extension_appendix")
    out.insert(1, "finance_variable_role", "appendix_extension_proxy")
    out.insert(2, "finance_variable", "private_credit_to_gdp_appendix_wdi_extended")
    out.insert(3, "finance_extension_method", "gfdd_2021_level_ratio_spliced_with_wdi_2022_2023")
    return out


def coverage_audit(master: pd.DataFrame) -> pd.DataFrame:
    sample_codes = sorted(set(rq1.EAST_ASIA_CODES))
    rows = []
    for code in sample_codes:
        d = master[(master["country_code"] == code) & (master["year"].between(1990, 2023))].copy()
        rows.append(
            {
                "analysis_id": "rq1_finance_extension_appendix",
                "country_code": code,
                "n_credit_nonmissing_1990_2023": int(d["credit_share"].notna().sum()),
                "first_credit_year": int(d.loc[d["credit_share"].notna(), "year"].min()) if d["credit_share"].notna().any() else np.nan,
                "last_credit_year": int(d.loc[d["credit_share"].notna(), "year"].max()) if d["credit_share"].notna().any() else np.nan,
                "credit_2021": float(d.loc[d["year"] == 2021, "credit_share"].iloc[0]) if (d["year"] == 2021).any() else np.nan,
                "credit_2022": float(d.loc[d["year"] == 2022, "credit_share"].iloc[0]) if (d["year"] == 2022).any() else np.nan,
                "credit_2023": float(d.loc[d["year"] == 2023, "credit_share"].iloc[0]) if (d["year"] == 2023).any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    if not FINANCE_EXTENSION.exists():
        raise FileNotFoundError(
            f"Missing {FINANCE_EXTENSION}. Run python/build_appendix_finance_extension.py first."
        )

    RAW_RESULTS.mkdir(parents=True, exist_ok=True)
    master = build_master_panel_with_finance(FINANCE_EXTENSION)
    specs = rq1.build_specs()
    rows = [rq1.run_spec(master, spec) for spec in specs]
    final_long = rq1.dedup(pd.DataFrame(rows))
    final_long = add_appendix_metadata(final_long)

    sort_cols = [
        "sample_name",
        "sample_variant",
        "dep_var",
        "horizon_y",
        "open_measure",
        "threshold_c0",
        "controls_tag",
        "kaopen_status",
        "inflation_status",
        "se_type",
        "time_fe_mode",
    ]
    final_long = final_long.sort_values(sort_cols).reset_index(drop=True)

    final_long.to_csv(RAW_RESULTS / f"{OUT_PREFIX}_fe_results_long.csv", index=False, encoding="utf-8")

    headline_rows = []
    for spec_id, dep in [("EA_MAIN_RTFPNA", "rtfpna"), ("EA_MAIN_TFPCD", "tfp_cd")]:
        mask = (
            (final_long["sample_name"] == "east_asia_ex_hkg")
            & (final_long["sample_variant"] == "full_sample")
            & (final_long["dep_var"] == dep)
            & (final_long["horizon_y"] == 1)
            & (final_long["open_measure"] == "import_share")
            & (np.isclose(final_long["threshold_c0"], 1.0))
            & (final_long["controls_tag"] == "baseline")
            & (final_long["se_type"] == "panel_hac")
            & (final_long["time_fe_mode"] == "trend_events")
        )
        row = final_long[mask].iloc[0].copy()
        row["spec_id"] = spec_id
        headline_rows.append(row)
    headline = pd.DataFrame(headline_rows)
    headline.to_csv(RAW_RESULTS / f"{OUT_PREFIX}_spec_lock_headline_fe_simple.csv", index=False, encoding="utf-8")

    table3 = final_long[
        (final_long["sample_name"] == "east_asia_ex_hkg")
        & (final_long["sample_variant"] == "full_sample")
        & (final_long["controls_tag"] == "baseline")
        & (final_long["se_type"] == "panel_hac")
        & (final_long["time_fe_mode"] == "trend_events")
        & (np.isclose(final_long["threshold_c0"], 1.0))
        & (final_long["horizon_y"].isin([1, 3]))
        & (final_long["open_measure"].isin(["import_share", "trade_share"]))
    ].copy()
    table3.to_csv(RAW_RESULTS / f"{OUT_PREFIX}_table3_fe_eastasia_ex_hkg.csv", index=False, encoding="utf-8")

    table3b = final_long[
        (final_long["sample_name"] == "east_asia")
        & (final_long["sample_variant"] == "full_sample")
        & (final_long["controls_tag"] == "baseline")
        & (final_long["se_type"] == "panel_hac")
        & (final_long["time_fe_mode"] == "trend_events")
        & (np.isclose(final_long["threshold_c0"], 1.0))
        & (final_long["horizon_y"] == 1)
        & (final_long["open_measure"].isin(["import_share", "trade_share"]))
    ].copy()
    table3b.to_csv(RAW_RESULTS / f"{OUT_PREFIX}_table3b_fe_include_hkg.csv", index=False, encoding="utf-8")

    cov = coverage_audit(master)
    cov.to_csv(RAW_RESULTS / f"{OUT_PREFIX}_coverage_audit.csv", index=False, encoding="utf-8")

    print(f"Wrote RQ1 appendix finance-extension outputs to {RAW_RESULTS}")


if __name__ == "__main__":
    main()
