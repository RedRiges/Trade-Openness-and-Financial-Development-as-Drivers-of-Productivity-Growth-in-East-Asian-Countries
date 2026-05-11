from pathlib import Path

import pandas as pd

import run_rq1_fe as rq1
import run_rq2_comparative_fe as rq2
from run_rq1_finance_extension_appendix import build_master_panel_with_finance


ROOT = Path(__file__).resolve().parents[1]
VAR = ROOT / "var"
RAW_RESULTS = ROOT / "raw_results" / "rq2"
FINANCE_EXTENSION = VAR / "private_credit_to_gdp_appendix_wdi_extended.csv"

OUT_PREFIX = "appendix_finance_extension"


def prepare_panel() -> pd.DataFrame:
    master = build_master_panel_with_finance(FINANCE_EXTENSION)

    rtfp = (
        rq1.build_horizon_panel(master, dep_var="rtfpna", horizon_y=1)[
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
        rq1.build_horizon_panel(master, dep_var="tfp_cd", horizon_y=1)[
            ["country_code", "year", "tfp_growth"]
        ]
        .rename(columns={"tfp_growth": "tfp_growth_tfp_cd"})
        .copy()
    )

    panel = rtfp.merge(tfpcd, on=["country_code", "year"], how="left")
    panel = panel[(panel["year"] >= rq2.YEAR_MIN) & (panel["year"] <= rq2.YEAR_MAX)].copy()
    panel["country_code"] = panel["country_code"].astype(str).str.strip().str.upper()
    panel["korea_dummy"] = (panel["country_code"] == "KOR").astype(int)
    panel.insert(0, "analysis_id", "rq2_finance_extension_appendix")
    panel.insert(1, "finance_variable_role", "appendix_extension_proxy")
    panel.insert(2, "finance_variable", "private_credit_to_gdp_appendix_wdi_extended")
    panel.insert(3, "finance_extension_method", "gfdd_2021_level_ratio_spliced_with_wdi_2022_2023")

    cols = [
        "analysis_id",
        "finance_variable_role",
        "finance_variable",
        "finance_extension_method",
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
    return panel[cols].sort_values(["country_code", "year"]).reset_index(drop=True)


def add_appendix_metadata(df: pd.DataFrame, analysis_id: str) -> pd.DataFrame:
    out = df.copy()
    out.insert(0, "analysis_id_appendix", analysis_id)
    out.insert(1, "finance_variable_role", "appendix_extension_proxy")
    out.insert(2, "finance_variable", "private_credit_to_gdp_appendix_wdi_extended")
    out.insert(3, "finance_extension_method", "gfdd_2021_level_ratio_spliced_with_wdi_2022_2023")
    return out


def main() -> None:
    if not FINANCE_EXTENSION.exists():
        raise FileNotFoundError(
            f"Missing {FINANCE_EXTENSION}. Run python/build_appendix_finance_extension.py first."
        )

    RAW_RESULTS.mkdir(parents=True, exist_ok=True)
    panel = prepare_panel()
    model_panel = panel.drop(
        columns=["analysis_id", "finance_variable_role", "finance_variable", "finance_extension_method"]
    )

    main_abc_spec = add_appendix_metadata(rq2.build_main_abc(model_panel), "rq2_finance_extension_main_abc")
    main_abc_spec.to_csv(RAW_RESULTS / f"{OUT_PREFIX}_main_abc_spec.csv", index=False, encoding="utf-8")

    print(f"Wrote RQ2 appendix finance-extension main A/B/C output to {RAW_RESULTS}")


if __name__ == "__main__":
    main()
