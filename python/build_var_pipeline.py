from pathlib import Path
import re

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "Input_Data"
VAR = ROOT / "var"
VAR.mkdir(parents=True, exist_ok=True)

year_cols = lambda df: [c for c in df.columns if re.fullmatch(r"\d{4}", str(c))]


# -----------------------------------------------------------------------------
# 1) Penn World Table -> productivity_penn / human_capital_penn
# -----------------------------------------------------------------------------
pwt_files = sorted((INPUT / "Penn World Table version 11.0").glob("*.xlsx"))
if not pwt_files:
    raise FileNotFoundError("PWT source not found in Input_Data/Penn World Table version 11.0")

pwt = pd.read_excel(
    pwt_files[0],
    sheet_name="Data",
    usecols=["countrycode", "country", "year", "rtfpna", "rgdpna", "rnna", "emp", "hc"],
)
pwt["country_code"] = pwt["countrycode"].astype(str).str.strip().str.upper()
pwt["country_name"] = pwt["country"].astype(str).str.strip()
pwt["year"] = pd.to_numeric(pwt["year"], errors="coerce")
pwt = pwt.dropna(subset=["country_code", "country_name", "year"]).copy()
pwt["year"] = pwt["year"].astype(int)
pwt["rtfpna"] = pd.to_numeric(pwt["rtfpna"], errors="coerce")
pwt["rgdpna"] = pd.to_numeric(pwt["rgdpna"], errors="coerce")
pwt["rnna"] = pd.to_numeric(pwt["rnna"], errors="coerce")
pwt["emp"] = pd.to_numeric(pwt["emp"], errors="coerce")
pwt["hc"] = pd.to_numeric(pwt["hc"], errors="coerce")

productivity_penn = pwt[["country_name", "country_code", "year", "rtfpna"]].copy()
human_capital_penn = pwt[["country_name", "country_code", "year", "hc"]].copy()
pwt_panel = pwt[["country_code", "year", "rgdpna", "rnna", "emp", "hc"]].copy()

pwt_country_map = (
    pwt[["country_name", "country_code"]]
    .drop_duplicates()
    .sort_values(["country_name", "country_code"])
    .reset_index(drop=True)
)


# -----------------------------------------------------------------------------
# 2) WDI wide sources
# -----------------------------------------------------------------------------
wdi_patterns = {
    "trade_openness": "Trade (percent of GDP) - World Bank/API_*.csv",
    "imports": "Imports (percent of GDP) - World Bank/API_*.csv",
    "stocks_traded_to_gdp": "Stocks traded, total value (percent of GDP) - World Bank/API_*.csv",
    "inflation": "CPI - World Bank/API_*.csv",
    "terms_of_trade": "Net barter terms of trade index (2015 = 100) - World Bank/API_*.csv",
    "population_growth": "Population growth (annual %) - World Bank/API_*.csv",
}

wide_tables: dict[str, pd.DataFrame] = {}

for out_name, pattern in wdi_patterns.items():
    files = sorted(INPUT.glob(pattern))
    if not files:
        raise FileNotFoundError(f"WDI source not found: {pattern}")

    df = pd.read_csv(files[0], skiprows=4, encoding="utf-8-sig")
    df = df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed")], errors="ignore")
    df = df.drop(columns=["Indicator Name", "Indicator Code"], errors="ignore")
    df = df.rename(columns={"Country Name": "country_name", "Country Code": "country_code"})
    df["country_code"] = df["country_code"].astype(str).str.strip().str.upper()

    y = year_cols(df)
    for c in y:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    y = sorted(y, key=int)
    base = [c for c in df.columns if c not in y]
    ordered = ["country_name", "country_code"] + [c for c in base if c not in {"country_name", "country_code"}] + y
    wide_tables[out_name] = df[ordered]


# -----------------------------------------------------------------------------
# 3) GFDD wide sources
# -----------------------------------------------------------------------------
gfdd_patterns = {
    "private_credit_to_gdp": "Private credit by deposit money banks and other financial institutions to GDP (percent) - World Bank/*_Data.csv",
    "deposit_money_banks_assets_to_gdp": "Deposit money banks*assets to GDP - World Bank/*_Data.csv",
}

for out_name, pattern in gfdd_patterns.items():
    files = sorted(INPUT.glob(pattern))
    if not files:
        raise FileNotFoundError(f"GFDD source not found: {pattern}")

    df = pd.read_csv(files[0], encoding="cp1252", na_values=[".."])
    df = df.head(225).copy()
    df = df.drop(columns=["Series Name", "Series Code"], errors="ignore")
    df = df.rename(columns={"Country Name": "country_name", "Country Code": "country_code"})

    rename_year = {}
    for c in df.columns:
        m = re.fullmatch(r"(\d{4}) \[YR\d{4}\]", str(c))
        if m:
            rename_year[c] = m.group(1)
    df = df.rename(columns=rename_year)
    df["country_code"] = df["country_code"].astype(str).str.strip().str.upper()

    y = year_cols(df)
    for c in y:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    y = sorted(y, key=int)
    base = [c for c in df.columns if c not in y]
    ordered = ["country_name", "country_code"] + [c for c in base if c not in {"country_name", "country_code"}] + y
    wide_tables[out_name] = df[ordered]


# -----------------------------------------------------------------------------
# 4) WGI (.EST only)
# -----------------------------------------------------------------------------
wgi_file = INPUT / "WGI - World Bank" / "WGICSV.csv"
if not wgi_file.exists():
    raise FileNotFoundError("WGI source not found")

wgi = pd.read_csv(wgi_file, encoding="utf-8-sig")
wgi = wgi[wgi["Indicator Code"].astype(str).str.endswith(".EST")].copy()
wgi = wgi.rename(
    columns={
        "Country Name": "country_name",
        "Country Code": "country_code",
        "Indicator Name": "indicator_name",
        "Indicator Code": "indicator_code",
    }
)
wgi["country_code"] = wgi["country_code"].astype(str).str.strip().str.upper()
for c in year_cols(wgi):
    wgi[c] = pd.to_numeric(wgi[c], errors="coerce")
wgi_years = sorted(year_cols(wgi), key=int)
wgi_estimates = wgi[["country_name", "country_code", "indicator_name", "indicator_code"] + wgi_years].copy()


# -----------------------------------------------------------------------------
# 5) KAOPEN
# -----------------------------------------------------------------------------
kaopen_files = sorted((INPUT / "kaopen_2023").glob("*.xls"))
if not kaopen_files:
    raise FileNotFoundError("KAOPEN source not found")

kaopen = pd.read_excel(kaopen_files[0])
kaopen = kaopen.rename(columns={"ccode": "country_code"})
kaopen = kaopen[["country_name", "country_code", "year", "kaopen", "ka_open"]].copy()
kaopen["country_code"] = kaopen["country_code"].astype(str).str.strip().str.upper()
kaopen["year"] = pd.to_numeric(kaopen["year"], errors="coerce").astype("Int64")
kaopen["kaopen"] = pd.to_numeric(kaopen["kaopen"], errors="coerce")
kaopen["ka_open"] = pd.to_numeric(kaopen["ka_open"], errors="coerce")


# -----------------------------------------------------------------------------
# 6) EWN (Dataset sheet)
# -----------------------------------------------------------------------------
ewn_files = sorted((INPUT / "EWN").glob("*.xlsx"))
if not ewn_files:
    raise FileNotFoundError("EWN source not found")

preferred = [p for p in ewn_files if "4.9.26" in p.name]
ewn_path = preferred[0] if preferred else sorted(ewn_files, key=lambda p: p.stat().st_mtime, reverse=True)[0]

ewn = pd.read_excel(ewn_path, sheet_name="Dataset")
ewn = ewn[
    [
        "Country",
        "Year",
        "GDP (US$)",
        "Total assets",
        "Total liabilities",
        "FDI assets (stock)",
        "FDI liabilities (stock)",
        "Portfolio equity assets (stock)",
        "Portfolio equity liabilities (stock)",
        "Debt assets (stock)",
        "Debt liabilities (stock)",
        "Portfolio debt assets",
        "Portfolio debt liabilities",
        "Other investment assets",
        "Other investment liabilities",
        "financial derivatives (assets)",
        "financial derivatives (liab)",
        "FX Reserves minus gold",
        "Monetary Gold",
    ]
].rename(
    columns={
        "Country": "country_name",
        "Year": "year",
        "GDP (US$)": "gdp_usd",
        "Total assets": "total_assets",
        "Total liabilities": "total_liabilities",
        "FDI assets (stock)": "fdi_assets",
        "FDI liabilities (stock)": "fdi_liabilities",
        "Portfolio equity assets (stock)": "peq_assets",
        "Portfolio equity liabilities (stock)": "peq_liabilities",
        "Debt assets (stock)": "debt_assets",
        "Debt liabilities (stock)": "debt_liabilities",
        "Portfolio debt assets": "port_debt_assets",
        "Portfolio debt liabilities": "port_debt_liabilities",
        "Other investment assets": "other_inv_assets",
        "Other investment liabilities": "other_inv_liabilities",
        "financial derivatives (assets)": "fin_deriv_assets",
        "financial derivatives (liab)": "fin_deriv_liabilities",
        "FX Reserves minus gold": "fx_reserves",
        "Monetary Gold": "monetary_gold",
    }
)
ewn["country_name"] = ewn["country_name"].astype(str).str.strip()
ewn["year"] = pd.to_numeric(ewn["year"], errors="coerce")
ewn = ewn.dropna(subset=["country_name", "year"]).copy()
ewn["year"] = ewn["year"].astype(int)

ewn_to_pwt_name = {
    "Bahamas, The": "Bahamas",
    "Bolivia": "Bolivia (Plurinational State of)",
    "Cape Verde": "Cabo Verde",
    "Central African Rep.": "Central African Republic",
    "China,P.R.: Mainland": "China",
    "China,P.R.:Macao": "China, Macao SAR",
    "Congo, Dem. Rep. of": "D.R. of the Congo",
    "Congo, Republic of": "Congo",
    "Czech Republic": "Czechia",
    "Gambia, The": "Gambia",
    "Hong Kong": "China, Hong Kong SAR",
    "Iran, Islamic Republic of": "Iran (Islamic Republic of)",
    "Korea": "Republic of Korea",
    "Kyrgyz Republic": "Kyrgyzstan",
    "Lao People's Dem.Rep": "Lao People's DR",
    "Moldova": "Republic of Moldova",
    "Russia": "Russian Federation",
    "Slovak Republic": "Slovakia",
    "Vietnam": "Viet Nam",
}
ewn["country_name"] = ewn["country_name"].replace(ewn_to_pwt_name)

pwt_name_to_code = dict(zip(pwt_country_map["country_name"], pwt_country_map["country_code"]))
ewn["country_code"] = ewn["country_name"].map(pwt_name_to_code)
missing_names = sorted(ewn.loc[ewn["country_code"].isna(), "country_name"].dropna().unique().tolist())
if missing_names:
    print(f"EWN: dropping {len(missing_names)} unmapped country names.")
ewn = ewn[ewn["country_code"].notna()].copy()
ewn["country_code"] = ewn["country_code"].astype(str).str.strip().str.upper()

ewn_value_cols = [
    "gdp_usd",
    "total_assets",
    "total_liabilities",
    "fdi_assets",
    "fdi_liabilities",
    "peq_assets",
    "peq_liabilities",
    "debt_assets",
    "debt_liabilities",
    "port_debt_assets",
    "port_debt_liabilities",
    "other_inv_assets",
    "other_inv_liabilities",
    "fin_deriv_assets",
    "fin_deriv_liabilities",
    "fx_reserves",
    "monetary_gold",
]
for c in ewn_value_cols:
    ewn[c] = pd.to_numeric(ewn[c], errors="coerce")
ewn_raw = ewn[["country_name", "country_code", "year"] + ewn_value_cols].copy()

# ewn_derived.csv from ewn_raw
ewn_derived = ewn_raw[
    ["country_code", "year", "total_assets", "total_liabilities", "gdp_usd"]
].copy()
for c in ["total_assets", "total_liabilities", "gdp_usd"]:
    ewn_derived[c] = pd.to_numeric(ewn_derived[c], errors="coerce")
ewn_derived["year"] = pd.to_numeric(ewn_derived["year"], errors="coerce")
ewn_derived["country_code"] = ewn_derived["country_code"].astype(str).str.strip().str.upper()

ewn_derived["ewn_assets_gdp"] = 100.0 * ewn_derived["total_assets"] / ewn_derived["gdp_usd"]
ewn_derived["ewn_liab_gdp"] = 100.0 * ewn_derived["total_liabilities"] / ewn_derived["gdp_usd"]
ewn_derived["ewn_integration_gdp"] = ewn_derived["ewn_assets_gdp"] + ewn_derived["ewn_liab_gdp"]
ewn_derived = ewn_derived.replace([float("inf"), float("-inf")], pd.NA)

if "ewn_liabilities_gdp" in ewn_derived.columns and "ewn_liab_gdp" not in ewn_derived.columns:
    ewn_derived = ewn_derived.rename(columns={"ewn_liabilities_gdp": "ewn_liab_gdp"})

ewn_derived = ewn_derived[["country_code", "year", "ewn_assets_gdp", "ewn_liab_gdp", "ewn_integration_gdp"]].copy()
ewn_derived = ewn_derived[ewn_derived["country_code"].str.fullmatch(r"[A-Z]{3}", na=False)].copy()
ewn_derived = ewn_derived.dropna(subset=["year"]).copy()
ewn_derived["year"] = ewn_derived["year"].astype(int)
ewn_derived = (
    ewn_derived.groupby(["country_code", "year"], as_index=False)[
        ["ewn_assets_gdp", "ewn_liab_gdp", "ewn_integration_gdp"]
    ]
    .mean()
)


# -----------------------------------------------------------------------------
# 7) Taiwan supplementation series
# -----------------------------------------------------------------------------
nia_files = sorted(INPUT.glob("Taiwan Data/Expenditures on Gross Domestic Product and Price Deflator-Annual*/*.csv"))
principal_files = sorted(INPUT.glob("Taiwan Data/Principal Figures*/*.csv"))
cbc_files = sorted(INPUT.glob("Taiwan Data/Monthly monetary, credit indicators*/*.csv"))
cpi_files = sorted(INPUT.glob("Taiwan Data/Time Series of Consumer Price Indices*/*.ods"))
if not nia_files or not principal_files or not cbc_files or not cpi_files:
    raise FileNotFoundError("Some Taiwan supplemental source files are missing")

nia = pd.read_csv(nia_files[0], encoding="utf-8-sig", header=3)
nia = nia.rename(
    columns={
        "Unnamed: 0": "year",
        "4.ExportsofGoodsandServices(4.1+4.2)": "exports",
        "5.ImportsofGoodsandServices(5.1+5.2)": "imports",
        "8.GDP": "gdp_million_ntd",
    }
)
nia = nia[["year", "exports", "imports", "gdp_million_ntd"]].copy()
nia["year"] = pd.to_numeric(nia["year"], errors="coerce")
nia = nia[nia["year"].between(1900, 2100)].copy()
nia["year"] = nia["year"].astype(int)
for c in ["exports", "imports", "gdp_million_ntd"]:
    nia[c] = pd.to_numeric(nia[c], errors="coerce")
nia["trade_openness"] = (nia["exports"] + nia["imports"]) / nia["gdp_million_ntd"] * 100.0
nia["imports_to_gdp"] = nia["imports"] / nia["gdp_million_ntd"] * 100.0

cbc = pd.read_csv(cbc_files[0], encoding="utf-8-sig")
cbc = cbc[["月", "主要金融機構放款與投資對象別-對民間部門債權-期底餘額-億元"]].copy()
cbc["月"] = cbc["月"].astype(str).str.strip()
cbc = cbc[cbc["月"].str.fullmatch(r"\d{4}M\d{2}", na=False)].copy()
cbc["year"] = cbc["月"].str.slice(0, 4).astype(int)
cbc["month"] = cbc["月"].str.slice(5, 7).astype(int)
cbc["private_credit_100m_ntd"] = pd.to_numeric(
    cbc["主要金融機構放款與投資對象別-對民間部門債權-期底餘額-億元"], errors="coerce"
)
cbc_dec = cbc[cbc["month"] == 12][["year", "private_credit_100m_ntd"]].copy()
credit_annual = cbc_dec.merge(nia[["year", "gdp_million_ntd"]], on="year", how="inner")
credit_annual["private_credit_to_gdp"] = (
    credit_annual["private_credit_100m_ntd"] * 10000.0 / credit_annual["gdp_million_ntd"]
)

principal = pd.read_csv(principal_files[0], encoding="utf-8-sig", header=2)
principal = principal.rename(columns={"Period": "year"})
principal = principal[["year", "Population (Mid-Year,Persons)"]].copy()
principal["year"] = pd.to_numeric(principal["year"], errors="coerce")
principal = principal[principal["year"].between(1900, 2100)].copy()
principal["year"] = principal["year"].astype(int)
principal["Population (Mid-Year,Persons)"] = pd.to_numeric(
    principal["Population (Mid-Year,Persons)"], errors="coerce"
)
principal = principal.sort_values("year")
principal["population_growth"] = principal["Population (Mid-Year,Persons)"].pct_change() * 100.0

cpi = pd.read_excel(cpi_files[0], engine="odf", header=3)
cpi = cpi.rename(columns={"Year": "year", "Index": "cpi_index"})
cpi = cpi[["year", "cpi_index"]].copy()
cpi["year"] = pd.to_numeric(cpi["year"], errors="coerce")
cpi = cpi[cpi["year"].between(1900, 2100)].copy()
cpi["year"] = cpi["year"].astype(int)
cpi["cpi_index"] = pd.to_numeric(cpi["cpi_index"], errors="coerce")
cpi = cpi.sort_values("year")
cpi["inflation"] = cpi["cpi_index"].pct_change() * 100.0

taiwan_series = {
    "trade_openness": {
        int(r["year"]): float(r["trade_openness"])
        for _, r in nia[["year", "trade_openness"]].dropna().iterrows()
    },
    "imports": {
        int(r["year"]): float(r["imports_to_gdp"])
        for _, r in nia[["year", "imports_to_gdp"]].dropna().iterrows()
    },
    "private_credit_to_gdp": {
        int(r["year"]): float(r["private_credit_to_gdp"])
        for _, r in credit_annual[["year", "private_credit_to_gdp"]].dropna().iterrows()
    },
    "population_growth": {
        int(r["year"]): float(r["population_growth"])
        for _, r in principal[["year", "population_growth"]].dropna().iterrows()
    },
    "inflation": {
        int(r["year"]): float(r["inflation"])
        for _, r in cpi[["year", "inflation"]].dropna().iterrows()
    },
}

for table_name in ["trade_openness", "imports", "private_credit_to_gdp", "population_growth", "inflation"]:
    df = wide_tables[table_name].copy()
    values = taiwan_series[table_name]
    df["country_code"] = df["country_code"].astype(str).str.strip().str.upper()

    for y in sorted(values):
        y_str = str(int(y))
        if y_str not in df.columns:
            df[y_str] = pd.NA

    mask = df["country_code"] == "TWN"
    if mask.any():
        idx = df.index[mask][0]
    else:
        idx = len(df)
        df.loc[idx, "country_name"] = "Taiwan, China"
        df.loc[idx, "country_code"] = "TWN"

    for y, v in values.items():
        if pd.notna(v):
            df.loc[idx, str(int(y))] = float(v)

    y = sorted(year_cols(df), key=int)
    base = [c for c in df.columns if c not in y]
    ordered = ["country_name", "country_code"] + [c for c in base if c not in {"country_name", "country_code"}] + y
    wide_tables[table_name] = df[ordered]


# -----------------------------------------------------------------------------
# 8) RQ3 tables (Korean TFP and Industry dependency)
# -----------------------------------------------------------------------------
tfp_path = INPUT / "Korea TFP - AsiaKLEMS/customize.ods"

if not tfp_path.exists():
    print("Korean TFP source not found. Writing an empty table.")
    korean_tfp = pd.DataFrame(columns=["code"])
else:
    korean_tfp = pd.read_excel(tfp_path, engine="odf")
    korean_tfp = korean_tfp.drop(
        columns=["Country", "Variable Step1", "Variable Step2", "DESC", "32-industry"],
        errors="ignore",
    )
    korean_tfp = korean_tfp.rename(columns={"CODE": "code"})
    if "code" not in korean_tfp.columns:
        korean_tfp["code"] = pd.NA

    tfp_year_cols = [c for c in korean_tfp.columns if re.fullmatch(r"\d{4}", str(c))]
    korean_tfp = korean_tfp.rename(columns={c: str(c) for c in tfp_year_cols})
    tfp_year_cols = sorted([str(c) for c in tfp_year_cols], key=int)
    korean_tfp = korean_tfp[["code"] + tfp_year_cols].copy()
    korean_tfp["code"] = korean_tfp["code"].astype(str).str.strip()
    for c in tfp_year_cols:
        korean_tfp[c] = pd.to_numeric(korean_tfp[c], errors="coerce")

dep_path = INPUT / "Industries Dependency/igan_mirzaei_panelB_by_industry_extdep.csv"

if not dep_path.exists():
    print("Industry dependency source not found. Writing an empty table.")
    industry_dependency = pd.DataFrame(columns=["industry", "isic", "ext_dep"])
else:
    industry_dependency = pd.read_csv(dep_path)
    industry_dependency = industry_dependency.drop(
        columns=["Row", "Investment_rate", "Estab_growth", "Share"],
        errors="ignore",
    )
    industry_dependency = industry_dependency.rename(
        columns={"Industry": "industry", "ISIC": "isic", "ExtDep": "ext_dep"}
    )
    for needed in ["industry", "isic", "ext_dep"]:
        if needed not in industry_dependency.columns:
            industry_dependency[needed] = pd.NA
    industry_dependency["ext_dep"] = pd.to_numeric(industry_dependency["ext_dep"], errors="coerce")
    industry_dependency = industry_dependency[["industry", "isic", "ext_dep"]]


# -----------------------------------------------------------------------------
# 9) Save outputs
# -----------------------------------------------------------------------------
outputs = {
    "productivity_penn.csv": productivity_penn,
    "human_capital_penn.csv": human_capital_penn,
    "pwt.csv": pwt_panel,
    "trade_openness.csv": wide_tables["trade_openness"],
    "imports.csv": wide_tables["imports"],
    "stocks_traded_to_gdp.csv": wide_tables["stocks_traded_to_gdp"],
    "private_credit_to_gdp.csv": wide_tables["private_credit_to_gdp"],
    "deposit_money_banks_assets_to_gdp.csv": wide_tables["deposit_money_banks_assets_to_gdp"],
    "inflation.csv": wide_tables["inflation"],
    "terms_of_trade.csv": wide_tables["terms_of_trade"],
    "population_growth.csv": wide_tables["population_growth"],
    "wgi_estimates.csv": wgi_estimates,
    "kaopen.csv": kaopen,
    "ewn_raw.csv": ewn_raw,
    "ewn_derived.csv": ewn_derived,
    "korean_tfp.csv": korean_tfp,
    "industry_dependency.csv": industry_dependency,
}

for filename, df in outputs.items():
    out = df.copy()
    if "country_code" in out.columns:
        out["country_code"] = out["country_code"].astype(str).str.strip().str.upper()
    out.to_csv(VAR / filename, index=False, encoding="utf-8")
    print(f"Wrote {VAR / filename}")


# -----------------------------------------------------------------------------
# 10) Validation checks
# -----------------------------------------------------------------------------
expected = [
    "productivity_penn.csv",
    "human_capital_penn.csv",
    "pwt.csv",
    "trade_openness.csv",
    "imports.csv",
    "stocks_traded_to_gdp.csv",
    "private_credit_to_gdp.csv",
    "deposit_money_banks_assets_to_gdp.csv",
    "inflation.csv",
    "terms_of_trade.csv",
    "population_growth.csv",
    "wgi_estimates.csv",
    "kaopen.csv",
    "ewn_raw.csv",
    "ewn_derived.csv",
    "korean_tfp.csv",
    "industry_dependency.csv",
]

for name in expected:
    if not (VAR / name).exists():
        raise RuntimeError(f"Missing expected output: {name}")

need_country_code = [
    "productivity_penn.csv",
    "human_capital_penn.csv",
    "pwt.csv",
    "trade_openness.csv",
    "imports.csv",
    "stocks_traded_to_gdp.csv",
    "private_credit_to_gdp.csv",
    "deposit_money_banks_assets_to_gdp.csv",
    "inflation.csv",
    "terms_of_trade.csv",
    "population_growth.csv",
    "wgi_estimates.csv",
    "kaopen.csv",
    "ewn_raw.csv",
    "ewn_derived.csv",
]
for name in need_country_code:
    cols = pd.read_csv(VAR / name, nrows=0).columns.tolist()
    if "country_code" not in cols:
        raise RuntimeError(f"{name} does not contain country_code")

pwt_cols = pd.read_csv(VAR / "pwt.csv", nrows=0).columns.tolist()
for c in ["country_code", "year", "rgdpna", "rnna", "emp", "hc"]:
    if c not in pwt_cols:
        raise RuntimeError(f"pwt.csv missing {c}")

tfp_cols = pd.read_csv(VAR / "korean_tfp.csv", nrows=0).columns.tolist()
if "code" not in tfp_cols:
    raise RuntimeError("korean_tfp.csv must contain code")

dep_cols = pd.read_csv(VAR / "industry_dependency.csv", nrows=0).columns.tolist()
for c in ["industry", "isic", "ext_dep"]:
    if c not in dep_cols:
        raise RuntimeError(f"industry_dependency.csv missing {c}")

for name in ["trade_openness.csv", "imports.csv", "private_credit_to_gdp.csv", "population_growth.csv", "inflation.csv"]:
    df = pd.read_csv(VAR / name, dtype={"country_code": "string"})
    if not (df["country_code"].fillna("").str.upper() == "TWN").any():
        raise RuntimeError(f"TWN not found in {name}")

wide_names = [
    "trade_openness.csv",
    "imports.csv",
    "stocks_traded_to_gdp.csv",
    "private_credit_to_gdp.csv",
    "deposit_money_banks_assets_to_gdp.csv",
    "inflation.csv",
    "terms_of_trade.csv",
    "population_growth.csv",
]
for name in wide_names:
    cols = pd.read_csv(VAR / name, nrows=0).columns.tolist()
    bad = [c for c in cols if c not in {"country_name", "country_code"} and not re.fullmatch(r"\d{4}", str(c))]
    if bad:
        raise RuntimeError(f"{name} has non-year columns in wide area: {bad}")

for name in ["private_credit_to_gdp.csv", "deposit_money_banks_assets_to_gdp.csv"]:
    df = pd.read_csv(VAR / name, dtype=str)
    bad = df["country_name"].fillna("").str.contains("Data from database|Last Updated", regex=True)
    if bad.any():
        raise RuntimeError(f"{name} still contains trailing metadata rows")

wgi_check = pd.read_csv(VAR / "wgi_estimates.csv")
if not wgi_check["indicator_code"].astype(str).str.endswith(".EST").all():
    raise RuntimeError("wgi_estimates.csv contains non-.EST indicators")

ewn_derived_check = pd.read_csv(VAR / "ewn_derived.csv")
required_ewn_cols = ["country_code", "year", "ewn_assets_gdp", "ewn_liab_gdp", "ewn_integration_gdp"]
for c in required_ewn_cols:
    if c not in ewn_derived_check.columns:
        raise RuntimeError(f"ewn_derived.csv missing {c}")
if not ewn_derived_check["country_code"].astype(str).str.fullmatch(r"[A-Z]{3}", na=False).all():
    raise RuntimeError("ewn_derived.csv has invalid country_code values")
year_num = pd.to_numeric(ewn_derived_check["year"], errors="coerce")
if not year_num.notna().all():
    raise RuntimeError("ewn_derived.csv has non-integer year values")
if not (year_num % 1 == 0).all():
    raise RuntimeError("ewn_derived.csv has non-integer year values")
ewn_derived_check["year"] = year_num.astype(int)
for c in ["ewn_assets_gdp", "ewn_liab_gdp", "ewn_integration_gdp"]:
    if pd.to_numeric(ewn_derived_check[c], errors="coerce").isin([float("inf"), float("-inf")]).any():
        raise RuntimeError(f"ewn_derived.csv has infinite values in {c}")
if ewn_derived_check.duplicated(["country_code", "year"]).any():
    raise RuntimeError("ewn_derived.csv has duplicate (country_code, year) rows")

cov_9023 = ewn_derived_check[
    (ewn_derived_check["year"] >= 1990) & (ewn_derived_check["year"] <= 2023)
].copy()
if cov_9023.empty:
    raise RuntimeError("ewn_derived.csv has no coverage in 1990-2023")

country_nonmissing = (
    cov_9023.assign(
        ewn_integration_num=pd.to_numeric(cov_9023["ewn_integration_gdp"], errors="coerce")
    )
    .groupby("country_code")["ewn_integration_num"]
    .apply(lambda s: s.notna().sum())
)
countries_with_12 = int((country_nonmissing >= 12).sum())
if countries_with_12 == 0:
    raise RuntimeError(
        "ewn_derived.csv has no country with >=12 non-missing ewn_integration_gdp points in 1990-2023"
    )
print(f"ewn_derived coverage check: {countries_with_12} countries have >=12 non-missing points (1990-2023).")

print("All validation checks passed.")
