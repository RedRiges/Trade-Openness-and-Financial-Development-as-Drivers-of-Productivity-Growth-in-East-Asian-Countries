from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
VAR = ROOT / "var"
RAW_RESULTS = ROOT / "raw_results" / "rq1"
RAW_RESULTS.mkdir(parents=True, exist_ok=True)

PWT_VAR_PATH = VAR / "pwt.csv"

EAST_ASIA_CODES = ["CHN", "HKG", "JPN", "KOR", "MAC", "MNG", "TWN"]
EAST_ASIA_EX_HKG_CODES = [c for c in EAST_ASIA_CODES if c != "HKG"]

EVENT_WINDOWS = {
    "evt_asian_post97": (1997, 2002),
    "evt_gfc": (2008, 2010),
    "evt_covid": (2020, 2021),
}

# aggregate pseudo-codes to exclude from world sample
AGGREGATE_CODES = {
    "ARB",
    "CSS",
    "CEB",
    "EAR",
    "EAS",
    "EAP",
    "ECA",
    "ECS",
    "EMU",
    "EUU",
    "FCS",
    "HIC",
    "IBD",
    "IBT",
    "IDA",
    "IDB",
    "IDX",
    "LAC",
    "LCN",
    "LDC",
    "LIC",
    "LMC",
    "LMY",
    "LTE",
    "MEA",
    "MIC",
    "MNA",
    "NAC",
    "OED",
    "OSS",
    "PSS",
    "PRE",
    "PST",
    "SAS",
    "SSA",
    "SSF",
    "SST",
    "TEA",
    "TEC",
    "TLA",
    "TMN",
    "TSA",
    "TSS",
    "UMC",
    "WLD",
}


def make_spec(
    sample_name: str,
    dep_var: str,
    horizon_y: int,
    open_measure: str,
    threshold_c0: float = 1.0,
    include_kaopen: bool = False,
    include_inflation: bool = False,
    se_type: str = "panel_hac",
    time_fe_mode: str = "trend_events",
) -> dict:
    if include_kaopen and include_inflation:
        controls_tag = "plus_kaopen_plus_inflation"
    elif include_kaopen:
        controls_tag = "plus_kaopen"
    elif include_inflation:
        controls_tag = "plus_inflation"
    else:
        controls_tag = "baseline"

    return {
        "sample_name": sample_name,
        "sample_variant": "full_sample",
        "dep_var": dep_var,
        "horizon_y": horizon_y,
        "open_measure": open_measure,
        "threshold_c0": threshold_c0,
        "include_kaopen": include_kaopen,
        "include_inflation": include_inflation,
        "controls_tag": controls_tag,
        "kaopen_status": "kaopen_on" if include_kaopen else "kaopen_off",
        "inflation_status": "inflation_on" if include_inflation else "inflation_off",
        "se_type": se_type,
        "time_fe_mode": time_fe_mode,
    }


def wide_to_long(path: Path, value_name: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    year_cols = [c for c in df.columns if str(c).isdigit()]
    out = df.melt(
        id_vars=["country_name", "country_code"],
        value_vars=year_cols,
        var_name="year",
        value_name=value_name,
    )
    out["country_code"] = out["country_code"].astype(str).str.strip().str.upper()
    out["year"] = pd.to_numeric(out["year"], errors="coerce").astype("Int64")
    out[value_name] = pd.to_numeric(out[value_name], errors="coerce")
    out = out.dropna(subset=["year"]).copy()
    out["year"] = out["year"].astype(int)
    return out


def load_pwt_tfp_panel() -> pd.DataFrame:
    if not PWT_VAR_PATH.exists():
        raise FileNotFoundError(f"Missing required file: {PWT_VAR_PATH}")

    pwt = pd.read_csv(PWT_VAR_PATH)
    pwt = pwt.rename(columns={"countrycode": "country_code", "country": "country_name"})
    needed = {"country_code", "year", "rgdpna", "rnna", "hc", "emp"}
    missing = sorted(list(needed - set(pwt.columns)))
    if missing:
        raise RuntimeError(f"{PWT_VAR_PATH} missing required columns: {missing}")

    pwt["country_code"] = pwt["country_code"].astype(str).str.strip().str.upper()
    pwt["year"] = pd.to_numeric(pwt["year"], errors="coerce").astype("Int64")
    pwt = pwt.dropna(subset=["country_code", "year"]).copy()
    pwt["year"] = pwt["year"].astype(int)
    for c in ["rgdpna", "rnna", "hc", "emp"]:
        pwt[c] = pd.to_numeric(pwt[c], errors="coerce")

    denom = np.power(pwt["rnna"], 1.0 / 3.0) * np.power(pwt["hc"] * pwt["emp"], 2.0 / 3.0)
    pwt["tfp_cd"] = pwt["rgdpna"] / denom


    if "rtfpna" in pwt.columns:
        pwt["rtfpna"] = pd.to_numeric(pwt["rtfpna"], errors="coerce")
        out = pwt[["country_code", "year", "rtfpna", "tfp_cd"]].copy()
    else:
        rtfp = pd.read_csv(VAR / "productivity_penn.csv")
        rtfp["country_code"] = rtfp["country_code"].astype(str).str.strip().str.upper()
        rtfp["year"] = pd.to_numeric(rtfp["year"], errors="coerce").astype("Int64")
        rtfp = rtfp.dropna(subset=["country_code", "year"]).copy()
        rtfp["year"] = rtfp["year"].astype(int)
        rtfp["rtfpna"] = pd.to_numeric(rtfp["rtfpna"], errors="coerce")
        out = rtfp[["country_name", "country_code", "year", "rtfpna"]].merge(
            pwt[["country_code", "year", "tfp_cd"]],
            on=["country_code", "year"],
            how="outer",
        )

    if "country_name" not in out.columns:
        if "country_name" in pwt.columns:
            names = (
                pwt[["country_code", "country_name"]]
                .dropna(subset=["country_code", "country_name"])
                .drop_duplicates(subset=["country_code"], keep="first")
            )
            out = out.merge(names, on="country_code", how="left")
        else:
            out["country_name"] = pd.NA

    out["country_name"] = out["country_name"].astype("string").fillna(out["country_code"])
    out["country_name"] = out["country_name"].astype(str).str.strip()
    out["country_code"] = out["country_code"].astype(str).str.strip().str.upper()
    out["year"] = pd.to_numeric(out["year"], errors="coerce").astype("Int64")
    out = out.dropna(subset=["country_code", "year"]).copy()
    out["year"] = out["year"].astype(int)
    out["rtfpna"] = pd.to_numeric(out["rtfpna"], errors="coerce")
    out["tfp_cd"] = pd.to_numeric(out["tfp_cd"], errors="coerce")
    return out[["country_name", "country_code", "year", "rtfpna", "tfp_cd"]]


def load_wgi_inst_quality() -> pd.DataFrame:
    wgi = pd.read_csv(VAR / "wgi_estimates.csv")
    wgi = wgi[wgi["indicator_code"].isin(["CC.EST", "RL.EST", "GE.EST"])].copy()
    year_cols = [c for c in wgi.columns if str(c).isdigit()]

    long = wgi.melt(
        id_vars=["country_name", "country_code", "indicator_code"],
        value_vars=year_cols,
        var_name="year",
        value_name="wgi_est",
    )
    long["country_code"] = long["country_code"].astype(str).str.strip().str.upper()
    long["year"] = pd.to_numeric(long["year"], errors="coerce").astype("Int64")
    long["wgi_est"] = pd.to_numeric(long["wgi_est"], errors="coerce")
    long = long.dropna(subset=["year"]).copy()
    long["year"] = long["year"].astype(int)

    quality = (
        long.groupby(["country_code", "year"], as_index=False)["wgi_est"]
        .mean()
        .rename(columns={"wgi_est": "wgi_inst_quality"})
    )
    return quality


def build_master_panel() -> pd.DataFrame:
    tfp = load_pwt_tfp_panel()

    imports = wide_to_long(VAR / "imports.csv", "import_share")
    trade = wide_to_long(VAR / "trade_openness.csv", "trade_share")
    credit = wide_to_long(VAR / "private_credit_to_gdp.csv", "credit_share")
    pop = wide_to_long(VAR / "population_growth.csv", "population_growth")
    inflation = wide_to_long(VAR / "inflation.csv", "inflation")

    kaopen = pd.read_csv(VAR / "kaopen.csv")
    kaopen["country_code"] = kaopen["country_code"].astype(str).str.strip().str.upper()
    kaopen["year"] = pd.to_numeric(kaopen["year"], errors="coerce").astype("Int64")
    kaopen["kaopen"] = pd.to_numeric(kaopen["kaopen"], errors="coerce")
    kaopen["ka_open"] = pd.to_numeric(kaopen["ka_open"], errors="coerce")
    kaopen = kaopen.dropna(subset=["year"]).copy()
    kaopen["year"] = kaopen["year"].astype(int)
    kaopen["kaopen_used"] = kaopen["kaopen"].where(kaopen["kaopen"].notna(), kaopen["ka_open"])
    kaopen = kaopen[["country_code", "year", "kaopen_used"]].drop_duplicates()

    wgi = load_wgi_inst_quality()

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


def add_block_window_controls(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["time_trend"] = out["block"] - 1990
    for name, (start, end) in EVENT_WINDOWS.items():
        out[name] = ((out["block"] <= end) & (out["block_end"] >= start)).astype(int)
    return out


def build_horizon_panel(master: pd.DataFrame, dep_var: str, horizon_y: int) -> pd.DataFrame:
    if dep_var not in {"rtfpna", "tfp_cd"}:
        raise ValueError(f"Unknown dep_var: {dep_var}")
    if horizon_y not in {1, 3}:
        raise ValueError(f"Unsupported horizon_y: {horizon_y}")

    df = master.copy()
    df = df.sort_values(["country_code", "year"]).copy()

    df.loc[df[dep_var] <= 0, dep_var] = np.nan
    df["ln_tfp"] = np.log(df[dep_var])

    if horizon_y == 1:
        df["ln_tfp_init"] = df.groupby("country_code")["ln_tfp"].shift(1)
        df["tfp_growth"] = df["ln_tfp"] - df["ln_tfp_init"]
        df["block"] = df["year"]
        df["block_end"] = df["year"]
        df = df[(df["year"] >= 1991) & (df["year"] <= 2023)].copy()
        return add_block_window_controls(df)

    h = horizon_y
    df["block"] = 1990 + ((df["year"] - 1990) // h) * h
    df["block_end"] = df["block"] + (h - 1)
    df = df[(df["block"] >= 1990) & (df["block_end"] <= 2023)].copy()
    if h == 3:
        df = df[df["block"] <= 2020].copy()

    rhs_cols = [
        "import_share",
        "trade_share",
        "credit_share",
        "population_growth",
        "wgi_inst_quality",
        "kaopen_used",
        "inflation",
    ]

    means = (
        df.groupby(["country_name", "country_code", "block", "block_end"], as_index=False)[rhs_cols]
        .mean()
    )

    start_rows = df[df["year"] == df["block"]][["country_code", "block", "ln_tfp"]].rename(
        columns={"ln_tfp": "ln_tfp_init"}
    )
    end_rows = df[df["year"] == df["block_end"]][["country_code", "block", "ln_tfp"]].rename(
        columns={"ln_tfp": "ln_tfp_end"}
    )

    out = means.merge(start_rows, on=["country_code", "block"], how="left").merge(
        end_rows, on=["country_code", "block"], how="left"
    )
    out["tfp_growth"] = out["ln_tfp_end"] - out["ln_tfp_init"]
    out = out.drop(columns=["ln_tfp_end"])
    return add_block_window_controls(out)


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


def fit_fe(
    df: pd.DataFrame,
    extra_controls: list[str],
    se_type: str,
    time_fe_mode: str,
) -> dict:
    regressors = [
        "ln_tfp_init",
        "open_var",
        "credit_base",
        "credit_excess",
        "open_x_credit_base",
        "open_x_credit_excess",
        "population_growth",
        "wgi_inst_quality",
    ] + extra_controls

    use_cols = ["country_code", "block", "tfp_growth"] + regressors
    if time_fe_mode == "trend_events":
        use_cols += ["time_trend", "evt_asian_post97", "evt_gfc", "evt_covid"]
    use = df[use_cols].dropna().copy()
    use["block"] = pd.to_numeric(use["block"], errors="coerce")
    use = use.dropna(subset=["block"]).copy()
    use = use.sort_values(["country_code", "block"]).copy()

    countries = sorted(use["country_code"].unique().tolist())
    country_cat = pd.Categorical(use["country_code"], categories=countries)
    country_dummies = pd.get_dummies(country_cat, prefix="fe_country", drop_first=True, dtype=float)
    country_dummies.index = use.index
    country_fe_cols = country_dummies.columns.tolist()
    use = pd.concat([use, country_dummies], axis=1)

    time_cols = []
    if time_fe_mode == "trend_events":
        time_cols = ["time_trend", "evt_asian_post97", "evt_gfc", "evt_covid"]
    elif time_fe_mode == "year_fe":
        blocks = [b for b in sorted(use["block"].dropna().unique().tolist()) if pd.notna(b)]
        block_cat = pd.Categorical(use["block"], categories=blocks)
        time_dummies = pd.get_dummies(block_cat, prefix="fe_time", drop_first=True, dtype=float)
        time_dummies.index = use.index
        time_cols = time_dummies.columns.tolist()
        use = pd.concat([use, time_dummies], axis=1)
    else:
        raise ValueError(f"Unsupported time_fe_mode: {time_fe_mode}")

    col_order = ["const"] + regressors + time_cols + country_fe_cols
    use["const"] = 1.0
    mat = use[col_order].astype(float)
    y_vec = use["tfp_growth"].astype(float)
    finite_mask = np.isfinite(mat.to_numpy()).all(axis=1) & np.isfinite(y_vec.to_numpy())
    use = use.loc[finite_mask].copy()

    X = use[col_order].to_numpy(dtype=float)
    y = use["tfp_growth"].to_numpy(dtype=float)
    groups = use["country_code"].to_numpy()

    try:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
    except np.linalg.LinAlgError:
        beta = np.linalg.pinv(X) @ y
    resid = y - X @ beta

    if se_type == "panel_hac":
        cov = _panel_hac_cov(X, resid, groups, maxlags=1)
    elif se_type == "country_cluster":
        cov = _cluster_cov(X, resid, groups)
    else:
        raise ValueError(f"Unsupported se_type: {se_type}")

    se = np.sqrt(np.clip(np.diag(cov), 0, np.inf))
    t = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    p = np.array([erfc(abs(v) / sqrt(2.0)) if np.isfinite(v) else np.nan for v in t])

    bmap = dict(zip(col_order, beta))
    semap = dict(zip(col_order, se))
    pmap = dict(zip(col_order, p))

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

    def stat_or_nan(stat_map: dict[str, float], term: str) -> float:
        val = stat_map.get(term, np.nan)
        try:
            out = float(val)
        except (TypeError, ValueError):
            return np.nan
        return out if np.isfinite(out) else np.nan

    out = {
        "n_obs": int(use.shape[0]),
        "n_countries": int(len(countries)),
        "b_open_x_credit_base": float(bmap["open_x_credit_base"]),
        "se_open_x_credit_base": float(semap["open_x_credit_base"]),
        "p_open_x_credit_base": float(pmap["open_x_credit_base"]),
        "b_open_x_credit_excess": float(bmap["open_x_credit_excess"]),
        "se_open_x_credit_excess": float(semap["open_x_credit_excess"]),
        "p_open_x_credit_excess": float(pmap["open_x_credit_excess"]),
        "b_open_var": float(bmap["open_var"]),
        "se_open_var": float(semap["open_var"]),
        "p_open_var": float(pmap["open_var"]),
        "b_credit_base": float(bmap["credit_base"]),
        "se_credit_base": float(semap["credit_base"]),
        "p_credit_base": float(pmap["credit_base"]),
        "b_credit_excess": float(bmap["credit_excess"]),
        "se_credit_excess": float(semap["credit_excess"]),
        "p_credit_excess": float(pmap["credit_excess"]),
        "b_ln_tfp_init": float(bmap["ln_tfp_init"]),
        "se_ln_tfp_init": float(semap["ln_tfp_init"]),
        "p_ln_tfp_init": float(pmap["ln_tfp_init"]),
        "r_squared": float(r_squared) if np.isfinite(r_squared) else np.nan,
        "adj_r_squared": float(adj_r_squared) if np.isfinite(adj_r_squared) else np.nan,
    }


    export_terms = [
        ("population_growth", "population_growth"),
        ("wgi_inst_quality", "wgi_inst_quality"),
        ("kaopen_used", "kaopen"),
        ("inflation", "inflation"),
        ("time_trend", "time_trend"),
        ("evt_asian_post97", "evt_asian_post97"),
        ("evt_gfc", "evt_gfc"),
        ("evt_covid", "evt_covid"),
    ]
    for term, alias in export_terms:
        out[f"b_{alias}"] = stat_or_nan(bmap, term)
        out[f"se_{alias}"] = stat_or_nan(semap, term)
        out[f"p_{alias}"] = stat_or_nan(pmap, term)

    return out


def select_sample_codes(master: pd.DataFrame, spec: dict) -> set[str]:
    if spec["sample_name"] == "east_asia":
        codes = set(EAST_ASIA_CODES)
    elif spec["sample_name"] == "east_asia_ex_hkg":
        codes = set(EAST_ASIA_EX_HKG_CODES)
    elif spec["sample_name"] == "world":
        codes = set(master["country_code"].dropna().astype(str).unique().tolist())
        codes = {c for c in codes if c not in AGGREGATE_CODES}
    else:
        raise ValueError(f"Unknown sample_name: {spec['sample_name']}")

    return codes


def prepare_estimation_sample(panel: pd.DataFrame, master: pd.DataFrame, spec: dict) -> pd.DataFrame:
    sample_codes = select_sample_codes(master, spec)
    d = panel[panel["country_code"].isin(sample_codes)].copy()
    d["open_var"] = d[spec["open_measure"]]

    required = [
        "tfp_growth",
        "ln_tfp_init",
        "open_var",
        "credit_share",
        "population_growth",
        "wgi_inst_quality",
        "country_code",
        "block",
    ]
    if spec["include_kaopen"]:
        required.append("kaopen_used")
    if spec["include_inflation"]:
        required.append("inflation")

    d = d.dropna(subset=required).copy()

    c0 = float(spec["threshold_c0"])
    d["credit_base"] = np.minimum(d["credit_share"], c0)
    d["credit_excess"] = np.maximum(d["credit_share"] - c0, 0.0)
    d["open_x_credit_base"] = d["open_var"] * d["credit_base"]
    d["open_x_credit_excess"] = d["open_var"] * d["credit_excess"]
    return d


def run_spec(master: pd.DataFrame, spec: dict) -> dict:
    horizon_panel = build_horizon_panel(master, dep_var=spec["dep_var"], horizon_y=spec["horizon_y"])
    sample = prepare_estimation_sample(horizon_panel, master, spec)

    extra_controls: list[str] = []
    if spec["include_kaopen"]:
        extra_controls.append("kaopen_used")
    if spec["include_inflation"]:
        extra_controls.append("inflation")

    fit = fit_fe(
        sample,
        extra_controls=extra_controls,
        se_type=spec["se_type"],
        time_fe_mode=spec["time_fe_mode"],
    )

    row = {
        "sample_name": spec["sample_name"],
        "sample_variant": spec["sample_variant"],
        "dep_var": spec["dep_var"],
        "horizon_y": spec["horizon_y"],
        "open_measure": spec["open_measure"],
        "threshold_c0": float(spec["threshold_c0"]),
        "controls_tag": spec["controls_tag"],
        "kaopen_status": spec["kaopen_status"],
        "inflation_status": spec["inflation_status"],
        "se_type": spec["se_type"],
        "time_fe_mode": spec["time_fe_mode"],
    }
    row.update(fit)
    return row


def dedup(df: pd.DataFrame) -> pd.DataFrame:
    key = [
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
    return df.sort_values(key).drop_duplicates(subset=key, keep="first").reset_index(drop=True)


def build_specs() -> list[dict]:
    specs: list[dict] = []

    # baseline RQ1  set
    for dep in ["rtfpna", "tfp_cd"]:
        specs.append(make_spec("east_asia_ex_hkg", dep, 1, "import_share", threshold_c0=1.0))
    specs.append(make_spec("east_asia_ex_hkg", "rtfpna", 3, "import_share", threshold_c0=1.0))
    specs.append(make_spec("east_asia_ex_hkg", "rtfpna", 1, "trade_share", threshold_c0=1.0))

    # Expanded rows
    for dep in ["rtfpna", "tfp_cd"]:
        for horizon in [1, 3]:
            for open_m in ["import_share", "trade_share"]:
                specs.append(make_spec("east_asia_ex_hkg", dep, horizon, open_m, threshold_c0=1.0))

    #  HKG robustness 
    for dep in ["rtfpna", "tfp_cd"]:
        for open_m in ["import_share", "trade_share"]:
            specs.append(make_spec("east_asia", dep, 1, open_m, threshold_c0=1.0))

    #Threshold robustness
    for dep in ["rtfpna", "tfp_cd"]:
        for c0 in [1.25, 1.5]:
            specs.append(make_spec("east_asia_ex_hkg", dep, 1, "import_share", threshold_c0=c0))

    # Control robustness (+kaopen  +inflation)
    for dep in ["rtfpna", "tfp_cd"]:
        specs.extend(
            [
                make_spec("east_asia_ex_hkg", dep, 1, "import_share", include_kaopen=True),
                make_spec("east_asia_ex_hkg", dep, 1, "import_share", include_inflation=True),
                make_spec("east_asia_ex_hkg", dep, 1, "import_share", include_kaopen=True, include_inflation=True),
            ]
        )

    # FE/SE stress tests 
    for dep in ["rtfpna", "tfp_cd"]:
        specs.extend(
            [
                make_spec("east_asia_ex_hkg", dep, 1, "import_share", se_type="country_cluster"),
                make_spec("east_asia_ex_hkg", dep, 1, "import_share", time_fe_mode="year_fe"),
                make_spec(
                    "east_asia_ex_hkg",
                    dep,
                    1,
                    "import_share",
                    se_type="country_cluster",
                    time_fe_mode="year_fe",
                ),
            ]
        )

    # World FE robustness (3-year context)
    specs.extend(
        [
            make_spec("world", "rtfpna", 3, "import_share"),
            make_spec("world", "rtfpna", 3, "import_share", include_kaopen=True),
            make_spec("world", "tfp_cd", 3, "import_share"),
            make_spec("world", "tfp_cd", 3, "import_share", include_kaopen=True),
            make_spec("world", "rtfpna", 3, "trade_share"),
            make_spec("world", "rtfpna", 3, "import_share", se_type="country_cluster"),
            make_spec("world", "rtfpna", 3, "import_share", time_fe_mode="year_fe"),
        ]
    )

    return specs


def main() -> None:
    master = build_master_panel()
    specs = build_specs()
    rows = [run_spec(master, spec) for spec in specs]
    final_long = dedup(pd.DataFrame(rows))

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

    # computed raw values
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

    headline = pd.DataFrame(headline_rows)[
        [
            "spec_id",
            "sample_name",
            "n_obs",
            "n_countries",
            "b_open_x_credit_base",
            "p_open_x_credit_base",
            "b_open_x_credit_excess",
            "p_open_x_credit_excess",
        ]
    ].sort_values("spec_id")

    headline.to_csv(RAW_RESULTS / "spec_lock_headline_fe_simple.csv", index=False, encoding="utf-8")
    final_long.to_csv(RAW_RESULTS / "final_fe_regime_results_long.csv", index=False, encoding="utf-8")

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
    table3.to_csv(RAW_RESULTS / "table3_fe_eastasia_ex_hkg.csv", index=False, encoding="utf-8")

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
    table3b.to_csv(RAW_RESULTS / "table3b_fe_include_hkg.csv", index=False, encoding="utf-8")

    appendix_a1 = final_long[
        (final_long["sample_name"] == "east_asia_ex_hkg")
        & (final_long["sample_variant"] == "full_sample")
        & (final_long["dep_var"].isin(["rtfpna", "tfp_cd"]))
        & (final_long["horizon_y"] == 1)
        & (final_long["open_measure"] == "import_share")
        & (final_long["controls_tag"] == "baseline")
        & (final_long["se_type"] == "panel_hac")
        & (final_long["time_fe_mode"] == "trend_events")
        & (final_long["threshold_c0"].isin([1.0, 1.25, 1.5]))
    ].copy()
    appendix_a1.to_csv(RAW_RESULTS / "appendix_a1_threshold.csv", index=False, encoding="utf-8")

    appendix_a2 = final_long[
        (
            (final_long["sample_name"] == "east_asia_ex_hkg")
            & (
                (final_long["controls_tag"].isin(["plus_kaopen", "plus_inflation", "plus_kaopen_plus_inflation"]))
                | (final_long["se_type"] == "country_cluster")
                | (final_long["time_fe_mode"] == "year_fe")
            )
        )
    ].copy()
    appendix_a2.to_csv(RAW_RESULTS / "appendix_a2_fe_stress.csv", index=False, encoding="utf-8")

    appendix_a4 = final_long[final_long["sample_name"] == "world"].copy()
    appendix_a4.to_csv(RAW_RESULTS / "appendix_a4_world_fe.csv", index=False, encoding="utf-8")

    print(f"Wrote raw RQ1 FE outputs to {RAW_RESULTS}")


if __name__ == "__main__":
    main()
