from pathlib import Path
import re

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "Input_Data"
VAR = ROOT / "var"
OUT = ROOT / "raw_results" / "appendix_finance_extension"

MAIN_FINANCE = VAR / "private_credit_to_gdp.csv"
EXTENDED_FINANCE = VAR / "private_credit_to_gdp_appendix_wdi_extended.csv"
EXTENDED_AUDIT = VAR / "private_credit_to_gdp_appendix_wdi_extended_audit.csv"

WDI_DIR = INPUT / "Domestic credit to private sector (percent of GDP) - World Bank WDI Appendix"
WDI_INDICATOR = "FS.AST.PRVT.GD.ZS"

APPENDIX_YEARS = [2022, 2023]
ANCHOR_YEAR = 2021


def year_cols(df: pd.DataFrame) -> list[str]:
    return sorted([c for c in df.columns if re.fullmatch(r"\d{4}", str(c))], key=int)


def read_wdi_domestic_credit() -> pd.DataFrame:
    files = sorted(WDI_DIR.glob(f"API_{WDI_INDICATOR}_*.csv"))
    if not files:
        raise FileNotFoundError(f"Missing WDI appendix source in {WDI_DIR}")

    df = pd.read_csv(files[0], skiprows=4, encoding="utf-8-sig")
    df = df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed")], errors="ignore")
    df = df.drop(columns=["Indicator Name", "Indicator Code"], errors="ignore")
    df = df.rename(columns={"Country Name": "country_name", "Country Code": "country_code"})
    df["country_code"] = df["country_code"].astype(str).str.strip().str.upper()
    for c in year_cols(df):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    cols = ["country_name", "country_code"] + year_cols(df)
    return df[cols].copy()


def safe_ratio(numerator: float, denominator: float) -> float:
    if pd.isna(numerator) or pd.isna(denominator) or float(denominator) == 0.0:
        return np.nan
    return float(numerator) / float(denominator)


def build_extended_finance() -> tuple[pd.DataFrame, pd.DataFrame]:
    main = pd.read_csv(MAIN_FINANCE)
    wdi = read_wdi_domestic_credit()

    main["country_code"] = main["country_code"].astype(str).str.strip().str.upper()
    for c in year_cols(main):
        main[c] = pd.to_numeric(main[c], errors="coerce")

    for y in APPENDIX_YEARS:
        y_col = str(y)
        if y_col not in main.columns:
            main[y_col] = np.nan

    wdi_by_code = wdi.set_index("country_code")
    extended = main.copy()
    audit_rows: list[dict] = []

    for idx, row in main.iterrows():
        code = str(row["country_code"]).strip().upper()
        wdi_row = wdi_by_code.loc[code] if code in wdi_by_code.index else None

        anchor_main = row.get(str(ANCHOR_YEAR), np.nan)
        ext_prev = anchor_main

        for y in APPENDIX_YEARS:
            y_col = str(y)
            prev_y_col = str(y - 1)
            original_main = row.get(y_col, np.nan)

            if pd.notna(original_main):
                extended_value = float(original_main)
                source_flag = "kept_main_existing"
                splice_ratio = np.nan
            elif wdi_row is None:
                extended_value = np.nan
                source_flag = "not_extended_no_wdi_country_match"
                splice_ratio = np.nan
            else:
                wdi_prev = pd.to_numeric(wdi_row.get(prev_y_col, np.nan), errors="coerce")
                wdi_current = pd.to_numeric(wdi_row.get(y_col, np.nan), errors="coerce")
                splice_ratio = safe_ratio(wdi_current, wdi_prev)
                if pd.notna(ext_prev) and pd.notna(splice_ratio):
                    extended_value = float(ext_prev) * float(splice_ratio)
                    source_flag = f"ratio_spliced_from_wdi_{WDI_INDICATOR}"
                else:
                    extended_value = np.nan
                    source_flag = "not_extended_missing_anchor_or_wdi_ratio"

            extended.loc[idx, y_col] = extended_value
            audit_rows.append(
                {
                    "country_code": code,
                    "country_name": row.get("country_name", ""),
                    "year": y,
                    "main_finance_variable": "private_credit_to_gdp",
                    "main_source": "GFDD.DI.12; Taiwan national-source supplement where present",
                    "appendix_extension_source": WDI_INDICATOR,
                    "main_value": float(original_main) if pd.notna(original_main) else np.nan,
                    "extended_value": float(extended_value) if pd.notna(extended_value) else np.nan,
                    "gfdd_anchor_2021": float(anchor_main) if pd.notna(anchor_main) else np.nan,
                    "wdi_previous_year_value": (
                        float(pd.to_numeric(wdi_row.get(prev_y_col, np.nan), errors="coerce"))
                        if wdi_row is not None and pd.notna(pd.to_numeric(wdi_row.get(prev_y_col, np.nan), errors="coerce"))
                        else np.nan
                    ),
                    "wdi_current_year_value": (
                        float(pd.to_numeric(wdi_row.get(y_col, np.nan), errors="coerce"))
                        if wdi_row is not None and pd.notna(pd.to_numeric(wdi_row.get(y_col, np.nan), errors="coerce"))
                        else np.nan
                    ),
                    "splice_ratio": float(splice_ratio) if pd.notna(splice_ratio) else np.nan,
                    "source_flag": source_flag,
                }
            )
            ext_prev = extended_value

    ordered_years = year_cols(extended)
    base_cols = [c for c in extended.columns if c not in ordered_years]
    extended = extended[["country_name", "country_code"] + [c for c in base_cols if c not in {"country_name", "country_code"}] + ordered_years]
    audit = pd.DataFrame(audit_rows).sort_values(["country_code", "year"]).reset_index(drop=True)
    return extended, audit


def build_source_tables(audit: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    source_table = pd.DataFrame(
        [
            {
                "variable_id": "private_credit_to_gdp",
                "role": "main_finance_variable",
                "used_in": "main RQ1/RQ2/RQ3 specifications",
                "source": "World Bank Global Financial Development Database GFDD.DI.12",
                "coverage_treatment": "Retained unchanged; Taiwan supplemented from CBC/DGBAS national sources where present.",
                "note": "Main estimates are intentionally unbalanced where GFDD coverage ends before 2023.",
            },
            {
                "variable_id": "private_credit_to_gdp_appendix_wdi_extended",
                "role": "appendix_extension_proxy",
                "used_in": "appendix RQ1/RQ2 finance coverage robustness only",
                "source": f"GFDD.DI.12 level through 2021 plus WDI {WDI_INDICATOR} movement for missing 2022-2023 values",
                "coverage_treatment": (
                    "2021 equals the main GFDD/Taiwan value. Missing 2022-2023 observations are ratio-spliced "
                    "using WDI year-to-year movements where WDI data are available."
                ),
                "note": "This proxy is not used in main specifications and should be labelled as an appendix extension.",
            },
        ]
    )

    coverage = (
        audit.assign(is_extended=audit["extended_value"].notna())
        .pivot_table(index=["country_code", "country_name"], columns="year", values="source_flag", aggfunc="first")
        .reset_index()
        .rename(columns={2022: "source_flag_2022", 2023: "source_flag_2023"})
    )
    values = (
        audit.pivot_table(index=["country_code", "country_name"], columns="year", values="extended_value", aggfunc="first")
        .reset_index()
        .rename(columns={2022: "extended_value_2022", 2023: "extended_value_2023"})
    )
    coverage = coverage.merge(values, on=["country_code", "country_name"], how="left")
    return source_table, coverage


def write_markdown_table(df: pd.DataFrame, path: Path) -> None:
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = [str(row[c]).replace("\n", " ").replace("|", "\\|") for c in cols]
        rows.append("| " + " | ".join(vals) + " |")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    VAR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    extended, audit = build_extended_finance()
    source_table, coverage = build_source_tables(audit)

    extended.to_csv(EXTENDED_FINANCE, index=False, encoding="utf-8")
    audit.to_csv(EXTENDED_AUDIT, index=False, encoding="utf-8")
    source_table.to_csv(OUT / "finance_variable_source_table.csv", index=False, encoding="utf-8")
    coverage.to_csv(OUT / "finance_extension_coverage_by_country.csv", index=False, encoding="utf-8")
    write_markdown_table(source_table, OUT / "finance_variable_source_table.md")

    print(f"Wrote appendix finance extension: {EXTENDED_FINANCE}")
    print(f"Wrote audit table: {EXTENDED_AUDIT}")
    print(f"Wrote source table: {OUT / 'finance_variable_source_table.csv'}")


if __name__ == "__main__":
    main()
