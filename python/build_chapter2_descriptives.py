from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
VAR = ROOT / "var"
INPUT = ROOT / "Input_Data"
OUT = ROOT / "raw_results" / "ch2"
OUT_CLEAN = OUT / "clean"
OUT_FIG_ROOT = ROOT / "chapter2_figures"
OUT_FIG_MAIN = OUT_FIG_ROOT / "main"
OUT_FIG_APPX = OUT_FIG_ROOT / "appendix"
OUT_TAB_MAIN = OUT / "tables" / "main"
OUT_TAB_APPX = OUT / "tables" / "appendix"

for p in [OUT_CLEAN, OUT_FIG_MAIN, OUT_FIG_APPX, OUT_TAB_MAIN, OUT_TAB_APPX]:
    p.mkdir(parents=True, exist_ok=True)

BASELINE_CODES = ["CHN", "JPN", "KOR", "MAC", "MNG", "TWN"]
MAJOR_PEERS_CODES = ["CHN", "JPN", "KOR", "TWN"]
KOREA_PEER_CODES = ["CHN", "JPN", "TWN"]
WITH_HKG_CODES = ["CHN", "JPN", "KOR", "MAC", "MNG", "TWN", "HKG"]
YEAR_MIN = 1990
YEAR_MAX = 2023
YEARS = list(range(YEAR_MIN, YEAR_MAX + 1))

COUNTRY_LABEL = {
    "CHN": "China",
    "JPN": "Japan",
    "KOR": "South Korea",
    "MAC": "Macao SAR",
    "MNG": "Mongolia",
    "TWN": "Taiwan",
    "HKG": "Hong Kong SAR",
}

STYLE_MAP = {
    "KOR": {"color": "#111111", "lw": 3.0, "ls": "-", "alpha": 1.0, "zorder": 5},
    "CHN": {"color": "#4E79A7", "lw": 1.7, "ls": "--", "alpha": 0.95, "zorder": 3},
    "JPN": {"color": "#59A14F", "lw": 1.7, "ls": "-.", "alpha": 0.95, "zorder": 3},
    "TWN": {"color": "#F28E2B", "lw": 1.7, "ls": ":", "alpha": 0.95, "zorder": 3},
    "MAC": {"color": "#9D9D9D", "lw": 1.4, "ls": "-", "alpha": 0.90, "zorder": 2},
    "MNG": {"color": "#B5B5B5", "lw": 1.4, "ls": (0, (3, 1, 1, 1)), "alpha": 0.90, "zorder": 2},
    "HKG": {"color": "#7F7F7F", "lw": 1.4, "ls": (0, (1, 1)), "alpha": 0.90, "zorder": 2},
}

SOURCE_FIG_2_1 = "Sources: Penn World Table 11.0 (GGDC), rgdpna."
SOURCE_FIG_2_2 = "Sources: Penn World Table 11.0 (GGDC), rgdpna and pop."
SOURCE_FIG_2_3 = "Sources: Penn World Table 11.0 (GGDC), rtfpna."
SOURCE_FIG_2_4 = "Sources: Penn World Table 11.0 (GGDC), rtfpna."
SOURCE_FIG_2_5 = "Sources: World Bank WDI (NE.IMP.GNFS.ZS); Taiwan supplemented from DGBAS."
SOURCE_FIG_2_6 = "Sources: World Bank WDI (NE.TRD.GNFS.ZS); Taiwan supplemented from DGBAS."
SOURCE_FIG_2_7 = (
    "Sources: Penn World Table 11.0 (rtfpna), World Bank WDI (NE.IMP.GNFS.ZS), "
    "World Bank GFDD (GFDD.DI.12), Taiwan DGBAS/CBC."
)
SOURCE_TABLE_2_1 = (
    "Sources: Penn World Table 11.0 (rgdpna, pop, rtfpna), "
    "World Bank WDI (NE.IMP.GNFS.ZS; NE.TRD.GNFS.ZS), "
    "World Bank GFDD (GFDD.DI.12), Taiwan DGBAS/CBC."
)
SOURCE_TABLE_2_2 = (
    "Sources: Penn World Table 11.0 (rgdpna, rtfpna), "
    "World Bank WDI (NE.IMP.GNFS.ZS), World Bank GFDD (GFDD.DI.12), Taiwan DGBAS/CBC."
)
NOTE_GROWTH = "Note: Growth rates are computed as 100 × Δln(x)."

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 120,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
    }
)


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
    out["year"] = pd.to_numeric(out["year"], errors="coerce")
    out[value_name] = pd.to_numeric(out[value_name], errors="coerce")
    out = out.dropna(subset=["year"]).copy()
    out["year"] = out["year"].astype(int)
    return out


def load_pwt_panel() -> pd.DataFrame:
    pwt_path = INPUT / "Penn World Table version 11.0" / "Penn World Table version 11.0.xlsx"
    cols = ["countrycode", "country", "year", "rgdpna", "pop", "rnna", "hc", "emp", "rtfpna"]
    pwt = pd.read_excel(pwt_path, sheet_name="Data", usecols=cols)
    pwt = pwt.rename(columns={"countrycode": "country_code", "country": "country_name"})
    pwt["country_code"] = pwt["country_code"].astype(str).str.strip().str.upper()
    pwt["country_name"] = pwt["country_name"].astype(str).str.strip()
    pwt["year"] = pd.to_numeric(pwt["year"], errors="coerce")
    pwt = pwt.dropna(subset=["country_code", "year"]).copy()
    pwt["year"] = pwt["year"].astype(int)

    for c in ["rgdpna", "pop", "rnna", "hc", "emp", "rtfpna"]:
        pwt[c] = pd.to_numeric(pwt[c], errors="coerce")

    pwt = pwt[(pwt["year"] >= YEAR_MIN) & (pwt["year"] <= YEAR_MAX)].copy()
    pwt = pwt[pwt["country_code"].str.fullmatch(r"[A-Z]{3}", na=False)].copy()

    # Real GDP per capita from real GDP  over population
    pwt["gdp_pc"] = np.where((pwt["rgdpna"] > 0) & (pwt["pop"] > 0), pwt["rgdpna"] / pwt["pop"], np.nan)

    # Alternative TFP (Cobb-Douglas)
    denom = np.power(pwt["rnna"], 1.0 / 3.0) * np.power(pwt["hc"] * pwt["emp"], 2.0 / 3.0)
    pwt["tfp_cd"] = np.where((denom > 0) & np.isfinite(denom), pwt["rgdpna"] / denom, np.nan)

    pwt = pwt.sort_values(["country_code", "year"]).copy()
    pwt["gdp_growth"] = pwt.groupby("country_code")["rgdpna"].transform(
        lambda s: 100.0 * (np.log(s) - np.log(s.shift(1)))
    )
    pwt["gdp_pc_growth"] = pwt.groupby("country_code")["gdp_pc"].transform(
        lambda s: 100.0 * (np.log(s) - np.log(s.shift(1)))
    )
    pwt["tfp_growth_rtfpna"] = pwt.groupby("country_code")["rtfpna"].transform(
        lambda s: 100.0 * (np.log(s) - np.log(s.shift(1)))
    )
    pwt["tfp_growth_tfpcd"] = pwt.groupby("country_code")["tfp_cd"].transform(
        lambda s: 100.0 * (np.log(s) - np.log(s.shift(1)))
    )

    base_1990 = (
        pwt[pwt["year"] == 1990][["country_code", "gdp_pc", "rtfpna"]]
        .rename(columns={"gdp_pc": "gdp_pc_base_1990", "rtfpna": "rtfpna_base_1990"})
        .drop_duplicates(subset=["country_code"])
    )
    pwt = pwt.merge(base_1990, on="country_code", how="left")
    pwt["gdp_pc_index_1990"] = np.where(
        (pwt["gdp_pc_base_1990"].notna()) & (pwt["gdp_pc_base_1990"] != 0),
        100.0 * pwt["gdp_pc"] / pwt["gdp_pc_base_1990"],
        np.nan,
    )
    pwt["rtfpna_index_1990"] = np.where(
        (pwt["rtfpna_base_1990"].notna()) & (pwt["rtfpna_base_1990"] != 0),
        100.0 * pwt["rtfpna"] / pwt["rtfpna_base_1990"],
        np.nan,
    )
    pwt = pwt.drop(columns=["gdp_pc_base_1990", "rtfpna_base_1990"])

    pwt["tfp_growth_rtfpna_ma3"] = pwt.groupby("country_code")["tfp_growth_rtfpna"].transform(
        lambda s: s.rolling(window=3, min_periods=1).mean()
    )

    return pwt[
        [
            "country_code",
            "country_name",
            "year",
            "rgdpna",
            "pop",
            "gdp_pc",
            "gdp_growth",
            "gdp_pc_growth",
            "gdp_pc_index_1990",
            "rtfpna",
            "tfp_cd",
            "rtfpna_index_1990",
            "tfp_growth_rtfpna",
            "tfp_growth_tfpcd",
            "tfp_growth_rtfpna_ma3",
        ]
    ].copy()


def load_wgi_quality() -> pd.DataFrame:
    wgi = pd.read_csv(VAR / "wgi_estimates.csv")
    wgi = wgi[wgi["indicator_code"].isin(["CC.EST", "RL.EST", "GE.EST"])].copy()
    year_cols = [c for c in wgi.columns if str(c).isdigit()]
    long = wgi.melt(
        id_vars=["country_code", "indicator_code"],
        value_vars=year_cols,
        var_name="year",
        value_name="wgi_est",
    )
    long["country_code"] = long["country_code"].astype(str).str.strip().str.upper()
    long["year"] = pd.to_numeric(long["year"], errors="coerce")
    long["wgi_est"] = pd.to_numeric(long["wgi_est"], errors="coerce")
    long = long.dropna(subset=["year"]).copy()
    long["year"] = long["year"].astype(int)

    out = (
        long.groupby(["country_code", "year"], as_index=False)["wgi_est"]
        .mean()
        .rename(columns={"wgi_est": "wgi_inst_quality"})
    )
    return out


def build_ch2_panel() -> pd.DataFrame:
    pwt = load_pwt_panel()

    imports = wide_to_long(VAR / "imports.csv", "import_share")
    trade = wide_to_long(VAR / "trade_openness.csv", "trade_share")
    credit = wide_to_long(VAR / "private_credit_to_gdp.csv", "credit_share")
    inflation = wide_to_long(VAR / "inflation.csv", "inflation")

    kaopen = pd.read_csv(VAR / "kaopen.csv")
    kaopen["country_code"] = kaopen["country_code"].astype(str).str.strip().str.upper()
    kaopen["year"] = pd.to_numeric(kaopen["year"], errors="coerce")
    kaopen["kaopen"] = pd.to_numeric(kaopen["kaopen"], errors="coerce")
    kaopen["ka_open"] = pd.to_numeric(kaopen["ka_open"], errors="coerce")
    kaopen = kaopen.dropna(subset=["year"]).copy()
    kaopen["year"] = kaopen["year"].astype(int)
    kaopen["kaopen_used"] = kaopen["kaopen"].where(kaopen["kaopen"].notna(), kaopen["ka_open"])
    kaopen = kaopen[["country_code", "year", "kaopen_used"]].drop_duplicates()

    wgi = load_wgi_quality()

    panel = (
        pwt.merge(imports[["country_code", "year", "import_share"]], on=["country_code", "year"], how="left")
        .merge(trade[["country_code", "year", "trade_share"]], on=["country_code", "year"], how="left")
        .merge(credit[["country_code", "year", "credit_share"]], on=["country_code", "year"], how="left")
        .merge(inflation[["country_code", "year", "inflation"]], on=["country_code", "year"], how="left")
        .merge(kaopen, on=["country_code", "year"], how="left")
        .merge(wgi, on=["country_code", "year"], how="left")
    )

    panel["country_name_clean"] = panel["country_code"].map(COUNTRY_LABEL).fillna(panel["country_name"])
    panel["is_baseline"] = panel["country_code"].isin(BASELINE_CODES).astype(int)
    panel["is_major_peer_set"] = panel["country_code"].isin(MAJOR_PEERS_CODES).astype(int)
    panel["is_korea_peer_set"] = panel["country_code"].isin(["KOR"] + KOREA_PEER_CODES).astype(int)
    panel["is_with_hkg"] = panel["country_code"].isin(WITH_HKG_CODES).astype(int)

    panel = panel[(panel["year"] >= YEAR_MIN) & (panel["year"] <= YEAR_MAX)].copy()
    return panel.sort_values(["country_code", "year"]).reset_index(drop=True)


def coverage_outputs(panel: pd.DataFrame, sample_codes: list[str], sample_name: str) -> None:
    vars_for_cov = [
        "gdp_growth",
        "gdp_pc",
        "gdp_pc_index_1990",
        "rtfpna",
        "rtfpna_index_1990",
        "tfp_growth_rtfpna",
        "import_share",
        "trade_share",
        "credit_share",
        "inflation",
        "kaopen_used",
        "wgi_inst_quality",
    ]
    sub = panel[panel["country_code"].isin(sample_codes)].copy()

    rows = []
    for code in sample_codes:
        g = sub[sub["country_code"] == code].copy()
        for v in vars_for_cov:
            avail = g[g[v].notna()]["year"]
            rows.append(
                {
                    "sample": sample_name,
                    "country_code": code,
                    "country": COUNTRY_LABEL.get(code, code),
                    "variable": v,
                    "n_nonmissing": int(avail.shape[0]),
                    "coverage_share_1990_2023": float(avail.shape[0] / len(YEARS)),
                    "first_year": int(avail.min()) if not avail.empty else np.nan,
                    "last_year": int(avail.max()) if not avail.empty else np.nan,
                }
            )

    cov = pd.DataFrame(rows)
    cov.to_csv(OUT_CLEAN / f"ch2_coverage_matrix_{sample_name}.csv", index=False, encoding="utf-8")

    cov_wide = cov.pivot_table(
        index=["country_code", "country"],
        columns="variable",
        values="n_nonmissing",
        aggfunc="first",
    ).reset_index()
    cov_wide.to_csv(OUT_CLEAN / f"ch2_coverage_matrix_{sample_name}_wide.csv", index=False, encoding="utf-8")


def missingness_summary(panel: pd.DataFrame, sample_codes: list[str], sample_name: str) -> pd.DataFrame:
    sub = panel[panel["country_code"].isin(sample_codes)].copy()
    vars_check = [
        "gdp_growth",
        "gdp_pc_index_1990",
        "rtfpna_index_1990",
        "tfp_growth_rtfpna",
        "import_share",
        "trade_share",
        "credit_share",
        "inflation",
        "kaopen_used",
        "wgi_inst_quality",
    ]

    out_rows = []
    for v in vars_check:
        miss = sub[v].isna().sum()
        total = sub.shape[0]
        out_rows.append(
            {
                "sample": sample_name,
                "variable": v,
                "n_total": int(total),
                "n_missing": int(miss),
                "missing_share": float(miss / total),
            }
        )

    out = pd.DataFrame(out_rows)
    out.to_csv(OUT_CLEAN / f"ch2_missingness_summary_{sample_name}.csv", index=False, encoding="utf-8")
    return out


def _save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=320, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _write_note_file(out_dir: Path, stem: str, title: str, note_text: str) -> None:
    text = f"Title: {title}\n\nCaption note:\n{note_text}\n"
    (out_dir / f"{stem}.note.txt").write_text(text, encoding="utf-8")


def _clear_figure_dir(path: Path) -> None:
    for ext in ("*.png", "*.pdf", "*.svg", "*.txt"):
        for f in path.glob(ext):
            f.unlink(missing_ok=True)


def _line_plot_by_country(
    df: pd.DataFrame,
    countries: list[str],
    y_col: str,
    title: str,
    y_label: str,
    stem: str,
    out_dir: Path,
    source_note: str,
    add_events: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 6.1))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for code in countries:
        g = df[df["country_code"] == code].sort_values("year")
        style = STYLE_MAP.get(code, {"color": "#888888", "lw": 1.5, "ls": "-", "alpha": 0.9, "zorder": 2})
        ax.plot(
            g["year"],
            g[y_col],
            label=COUNTRY_LABEL.get(code, code),
            color=style["color"],
            linewidth=style["lw"],
            linestyle=style["ls"],
            alpha=style["alpha"],
            zorder=style["zorder"],
        )

    if add_events:
        for x in [1997, 1998, 2008, 2020]:
            ax.axvline(x=x, color="#555555", linestyle=(0, (2, 2)), linewidth=1.0, alpha=0.8)

    ax.set_title(title, pad=8)
    ax.set_xlabel("Year")
    ax.set_ylabel(y_label)
    ax.set_xlim(YEAR_MIN, YEAR_MAX)
    ax.grid(axis="y", color="#D9D9D9", linestyle="-", linewidth=0.6, alpha=0.6)
    ax.legend(ncol=2, frameon=False, loc="upper left", fontsize=8, handlelength=2.4, borderaxespad=0.4)

    fig.subplots_adjust(bottom=0.12, top=0.90)
    _save_figure(fig, out_dir=out_dir, stem=stem)
    _write_note_file(out_dir=out_dir, stem=stem, title=title, note_text=source_note)


def make_figure_set(
    panel: pd.DataFrame,
    countries: list[str],
    prefix: str,
    out_dir: Path,
    fig_ids: Iterable[int] | None = None,
) -> None:
    sub = panel[panel["country_code"].isin(countries)].copy()
    ids = set(fig_ids) if fig_ids is not None else {1, 2, 3, 4, 5, 6}

    if 1 in ids:
        _line_plot_by_country(
            sub,
            countries,
            y_col="gdp_growth",
            title="Real GDP Growth, 1990-2023",
            y_label="Annual growth rate (%)",
            stem=f"{prefix}fig_2_1_gdp_growth",
            out_dir=out_dir,
            source_note=SOURCE_FIG_2_1 + " " + NOTE_GROWTH,
        )

    if 2 in ids:
        _line_plot_by_country(
            sub,
            countries,
            y_col="gdp_pc_index_1990",
            title="Real GDP per Capita Index (1990=100)",
            y_label="Index (1990=100)",
            stem=f"{prefix}fig_2_2_gdp_pc_index",
            out_dir=out_dir,
            source_note=SOURCE_FIG_2_2,
        )

    if 3 in ids:
        _line_plot_by_country(
            sub,
            countries,
            y_col="rtfpna_index_1990",
            title="TFP Index, Penn World Table measure, 1990=100",
            y_label="Index (1990=100)",
            stem=f"{prefix}fig_2_3_rtfpna_index",
            out_dir=out_dir,
            source_note=SOURCE_FIG_2_3,
        )

    if 4 in ids:
        _line_plot_by_country(
            sub,
            countries,
            y_col="tfp_growth_rtfpna_ma3",
            title="TFP Growth, PWT TFP measure, 3-Year Moving Average",
            y_label="Annual growth rate (%)",
            stem=f"{prefix}fig_2_4_tfp_growth_trend",
            out_dir=out_dir,
            source_note=SOURCE_FIG_2_4 + " " + NOTE_GROWTH,
        )

    if 5 in ids:
        _line_plot_by_country(
            sub,
            countries,
            y_col="import_share",
            title="Import Openness (Imports/GDP)",
            y_label="Percent of GDP",
            stem=f"{prefix}fig_2_5_import_openness",
            out_dir=out_dir,
            source_note=SOURCE_FIG_2_5,
        )

    if 6 in ids:
        _line_plot_by_country(
            sub,
            countries,
            y_col="trade_share",
            title="Trade Openness (Trade/GDP)",
            y_label="Percent of GDP",
            stem=f"{prefix}fig_2_6_trade_openness",
            out_dir=out_dir,
            source_note=SOURCE_FIG_2_6,
        )


def make_chapter_main_figures(panel: pd.DataFrame) -> None:
    # Chapter figures
    major = panel[panel["country_code"].isin(MAJOR_PEERS_CODES)].copy()
    baseline = panel[panel["country_code"].isin(BASELINE_CODES)].copy()

    _line_plot_by_country(
        major,
        MAJOR_PEERS_CODES,
        y_col="gdp_growth",
        title="Real GDP Growth, 1990-2023",
        y_label="Annual growth rate (%)",
        stem="fig_2_1_gdp_growth",
        out_dir=OUT_FIG_MAIN,
        source_note=SOURCE_FIG_2_1 + " " + NOTE_GROWTH,
    )

    _line_plot_by_country(
        major,
        MAJOR_PEERS_CODES,
        y_col="gdp_pc_index_1990",
        title="Real GDP per Capita Index (1990=100)",
        y_label="Index (1990=100)",
        stem="fig_2_2_gdp_pc_index",
        out_dir=OUT_FIG_MAIN,
        source_note=SOURCE_FIG_2_2,
    )

    _line_plot_by_country(
        baseline,
        BASELINE_CODES,
        y_col="rtfpna_index_1990",
        title="TFP Index, Penn World Table measure, 1990=100",
        y_label="Index (1990=100)",
        stem="fig_2_3_rtfpna_index",
        out_dir=OUT_FIG_MAIN,
        source_note=SOURCE_FIG_2_3,
    )

    _line_plot_by_country(
        major,
        MAJOR_PEERS_CODES,
        y_col="tfp_growth_rtfpna_ma3",
        title="TFP Growth, PWT TFP measure, 3-Year Moving Average",
        y_label="Annual growth rate (%)",
        stem="fig_2_4_tfp_growth_trend",
        out_dir=OUT_FIG_MAIN,
        source_note=SOURCE_FIG_2_4 + " " + NOTE_GROWTH,
    )

    _line_plot_by_country(
        major,
        MAJOR_PEERS_CODES,
        y_col="import_share",
        title="Import Openness (Imports/GDP)",
        y_label="Percent of GDP",
        stem="fig_2_5_import_openness",
        out_dir=OUT_FIG_MAIN,
        source_note=SOURCE_FIG_2_5,
    )


def make_figure_2_7(panel: pd.DataFrame) -> None:
    sub = panel[panel["country_code"].isin(["KOR"] + KOREA_PEER_CODES)].copy()

    peer_year = (
        sub[sub["country_code"].isin(KOREA_PEER_CODES)]
        .groupby("year", as_index=False)[["tfp_growth_rtfpna", "import_share", "credit_share"]]
        .mean()
        .rename(
            columns={
                "tfp_growth_rtfpna": "peer_tfp_growth",
                "import_share": "peer_import_share",
                "credit_share": "peer_credit_share",
            }
        )
    )

    kor = (
        sub[sub["country_code"] == "KOR"][
            ["year", "tfp_growth_rtfpna", "import_share", "credit_share"]
        ]
        .rename(
            columns={
                "tfp_growth_rtfpna": "kor_tfp_growth",
                "import_share": "kor_import_share",
                "credit_share": "kor_credit_share",
            }
        )
        .copy()
    )

    cmp = kor.merge(peer_year, on="year", how="outer").sort_values("year")

    fig, axes = plt.subplots(3, 1, figsize=(11.2, 12.0), sharex=True)
    fig.patch.set_facecolor("white")

    blocks = [
        ("kor_tfp_growth", "peer_tfp_growth", "Annual growth rate (%)", "A. TFP Growth"),
        ("kor_import_share", "peer_import_share", "Percent of GDP", "B. Import Openness"),
        ("kor_credit_share", "peer_credit_share", "Percent of GDP", "C. Domestic Credit"),
    ]

    for ax, (k_col, p_col, ylab, ttl) in zip(axes, blocks):
        ax.plot(
            cmp["year"],
            cmp[k_col],
            color="#111111",
            linewidth=2.8,
            linestyle="-",
            label="South Korea",
            zorder=5,
        )
        ax.plot(
            cmp["year"],
            cmp[p_col],
            color="#6E6E6E",
            linewidth=1.9,
            linestyle="--",
            label="Peer average (CHN, JPN, TWN)",
            zorder=4,
        )
        for x in [1997, 1998, 2008, 2020]:
            ax.axvline(x=x, color="#555555", linestyle=(0, (2, 2)), linewidth=1.0, alpha=0.85)
        ax.set_ylabel(ylab)
        ax.set_title(ttl, loc="left", fontsize=11)
        ax.grid(axis="y", color="#D9D9D9", linestyle="-", linewidth=0.6, alpha=0.6)
        ax.legend(frameon=False, loc="upper left", fontsize=8, handlelength=2.4)

    axes[-1].set_xlabel("Year")
    axes[-1].set_xlim(YEAR_MIN, YEAR_MAX)

    title = "South Korea vs Peer Average Around Break Years"
    fig.suptitle(title, y=0.965, fontsize=11)
    fig.subplots_adjust(bottom=0.08, hspace=0.34, top=0.91)

    _save_figure(fig, out_dir=OUT_FIG_MAIN, stem="fig_2_7_korea_vs_peers_breaks")
    _write_note_file(
        out_dir=OUT_FIG_MAIN,
        stem="fig_2_7_korea_vs_peers_breaks",
        title=title,
        note_text=(
            SOURCE_FIG_2_7
            + " "
            + NOTE_GROWTH
            + " Event lines: 1997 Asian crisis onset; 1998 Korean restructuring break; "
            + "2008 global financial crisis; 2020 pandemic shock. "
            + "Peer average is the unweighted annual mean across CHN, JPN, TWN."
        ),
    )


def table_2_1(panel: pd.DataFrame) -> pd.DataFrame:
    sub = panel[panel["country_code"].isin(BASELINE_CODES)].copy()
    out_rows = []
    for code in BASELINE_CODES:
        g = sub[sub["country_code"] == code].copy()

        core_complete = g[["gdp_growth", "tfp_growth_rtfpna", "import_share", "trade_share", "credit_share"]].notna().all(axis=1)
        out_rows.append(
            {
                "country_code": code,
                "country": COUNTRY_LABEL.get(code, code),
                "first_available_year_any_core": int(g.loc[g[["gdp_growth", "tfp_growth_rtfpna", "import_share", "trade_share", "credit_share"]].notna().any(axis=1), "year"].min()),
                "last_available_year_any_core": int(g.loc[g[["gdp_growth", "tfp_growth_rtfpna", "import_share", "trade_share", "credit_share"]].notna().any(axis=1), "year"].max()),
                "mean_gdp_growth": float(g["gdp_growth"].mean()),
                "mean_tfp_growth": float(g["tfp_growth_rtfpna"].mean()),
                "mean_import_share": float(g["import_share"].mean()),
                "mean_trade_share": float(g["trade_share"].mean()),
                "mean_credit_share": float(g["credit_share"].mean()),
                "n_obs_complete_core": int(core_complete.sum()),
            }
        )

    out = pd.DataFrame(out_rows)
    out = out.sort_values("country_code").reset_index(drop=True)
    return out


def table_2_2(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = panel[panel["country_code"].isin(["KOR"] + KOREA_PEER_CODES)].copy()
    sub = sub[sub["year"] != 1998].copy()

    def window_label(y: int) -> str:
        if 1990 <= y <= 1997:
            return "1990-1997"
        if 1999 <= y <= 2007:
            return "1999-2007"
        if 2008 <= y <= 2019:
            return "2008-2019"
        if 2020 <= y <= 2023:
            return "2020-2023"
        return "exclude"

    sub["window"] = sub["year"].apply(window_label)
    sub = sub[sub["window"] != "exclude"].copy()

    vars_use = {
        "gdp_growth": "GDP growth",
        "tfp_growth_rtfpna": "TFP growth (rtfpna)",
        "import_share": "Import share",
        "credit_share": "Credit share",
    }

    rows = []
    for var, label in vars_use.items():
        peer_year = (
            sub[sub["country_code"].isin(KOREA_PEER_CODES)]
            .groupby(["window", "year"], as_index=False)[var]
            .mean()
            .rename(columns={var: "peer_year_mean"})
        )

        peer_window = peer_year.groupby("window", as_index=False)["peer_year_mean"].mean()
        kor_window = (
            sub[sub["country_code"] == "KOR"]
            .groupby("window", as_index=False)[var]
            .mean()
            .rename(columns={var: "korea_mean"})
        )

        merged = kor_window.merge(peer_window, on="window", how="outer")
        merged["gap_kor_minus_peer"] = merged["korea_mean"] - merged["peer_year_mean"]
        merged["metric"] = label
        rows.append(merged)

    out_long = pd.concat(rows, ignore_index=True)
    order = ["1990-1997", "1999-2007", "2008-2019", "2020-2023"]
    out_long["window"] = pd.Categorical(out_long["window"], categories=order, ordered=True)
    out_long = out_long.sort_values(["window", "metric"]).reset_index(drop=True)

    out_wide = out_long.pivot_table(
        index="window",
        columns="metric",
        values=["korea_mean", "peer_year_mean", "gap_kor_minus_peer"],
        aggfunc="first",
        observed=False,
    )
    out_wide.columns = [f"{a}__{b}" for a, b in out_wide.columns]
    out_wide = out_wide.reset_index()

    return out_long, out_wide


def write_table_markdown(df: pd.DataFrame, title: str, note: str, out_path: Path, round_n: int = 3) -> None:
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_numeric_dtype(d[c]):
            d[c] = d[c].round(round_n)

    cols = [str(c) for c in d.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"

    body_lines = []
    for _, row in d.iterrows():
        vals = []
        for c in d.columns:
            v = row[c]
            if pd.isna(v):
                vals.append("")
            else:
                vals.append(str(v))
        body_lines.append("| " + " | ".join(vals) + " |")

    lines = [f"# {title}", "", header, sep] + body_lines + ["", f"*{note}*"]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_kor_credit_diagnostic() -> pd.DataFrame:
    credit = pd.read_csv(VAR / "private_credit_to_gdp.csv")
    bank_assets = pd.read_csv(VAR / "deposit_money_banks_assets_to_gdp.csv")

    kor_c = credit[credit["country_code"].astype(str).str.upper().eq("KOR")].copy()
    kor_b = bank_assets[bank_assets["country_code"].astype(str).str.upper().eq("KOR")].copy()

    years = list(range(2008, 2017))
    rows = []
    for y in years:
        ys = str(y)
        c = pd.to_numeric(kor_c[ys], errors="coerce").iloc[0] if ys in kor_c.columns and not kor_c.empty else np.nan
        b = pd.to_numeric(kor_b[ys], errors="coerce").iloc[0] if ys in kor_b.columns and not kor_b.empty else np.nan
        rows.append(
            {
                "year": y,
                "kor_credit_share_gfdd_di_12": float(c) if pd.notna(c) else np.nan,
                "kor_bank_assets_share_gfdd_di_02": float(b) if pd.notna(b) else np.nan,
            }
        )
    out = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)
    out["credit_yoy_change_pp"] = out["kor_credit_share_gfdd_di_12"].diff()
    out["bank_assets_yoy_change_pp"] = out["kor_bank_assets_share_gfdd_di_02"].diff()
    out.to_csv(OUT_CLEAN / "ch2_kor_credit_jump_check_2008_2016.csv", index=False, encoding="utf-8")
    return out


def main() -> None:
    panel = build_ch2_panel()
    _clear_figure_dir(OUT_FIG_MAIN)
    _clear_figure_dir(OUT_FIG_APPX)

    # Main cleaned dataset for chapter text and visuals
    ch2_main = panel[panel["country_code"].isin(BASELINE_CODES)].copy()
    ch2_main.to_csv(OUT_CLEAN / "ch2_descriptive_dataset_baseline_ex_hkg.csv", index=False, encoding="utf-8")

    # Supplemental cleaned samples
    panel[panel["country_code"].isin(WITH_HKG_CODES)].to_csv(
        OUT_CLEAN / "ch2_descriptive_dataset_with_hkg.csv", index=False, encoding="utf-8"
    )
    panel[panel["country_code"].isin(MAJOR_PEERS_CODES)].to_csv(
        OUT_CLEAN / "ch2_descriptive_dataset_major_peers.csv", index=False, encoding="utf-8"
    )

    # Coverage and missingness outputs
    coverage_outputs(panel, BASELINE_CODES, "baseline_ex_hkg")
    coverage_outputs(panel, WITH_HKG_CODES, "with_hkg")
    missingness_summary(panel, BASELINE_CODES, "baseline_ex_hkg")

    # Main chapter figures (single numbered version each)
    make_chapter_main_figures(panel)
    make_figure_2_7(panel)

    # Appendix alternatives:
    # full-sample versions for 2.1/2.2/2.4/2.5 + trade-openness variants
    make_figure_set(panel, BASELINE_CODES, prefix="appx_full_", out_dir=OUT_FIG_APPX, fig_ids=[1, 2, 4, 5, 6])
    make_figure_set(panel, MAJOR_PEERS_CODES, prefix="appx_major_", out_dir=OUT_FIG_APPX, fig_ids=[6])
    make_figure_set(panel, WITH_HKG_CODES, prefix="appx_with_hkg_", out_dir=OUT_FIG_APPX, fig_ids=[1, 2, 4, 5, 6])

    # Tables
    t21 = table_2_1(panel)
    t21.to_csv(OUT_TAB_MAIN / "table_2_1_sample_overview.csv", index=False, encoding="utf-8")
    write_table_markdown(
        t21,
        title="Table 2.1. Sample Overview by Country",
        note=SOURCE_TABLE_2_1 + " Means are unweighted over available yearly observations.",
        out_path=OUT_TAB_MAIN / "table_2_1_sample_overview.md",
        round_n=3,
    )

    t22_long, t22_wide = table_2_2(panel)
    t22_long.to_csv(OUT_TAB_MAIN / "table_2_2_korea_vs_peers_windows_long.csv", index=False, encoding="utf-8")
    t22_wide.to_csv(OUT_TAB_MAIN / "table_2_2_korea_vs_peers_windows_wide.csv", index=False, encoding="utf-8")

    write_table_markdown(
        t22_long,
        title="Table 2.2. Korea vs Peers Pre/Post Break Summary",
        note=SOURCE_TABLE_2_2
        + " Peer average is the unweighted annual mean of CHN/JPN/TWN, then averaged within each window."
        + " Window definitions: 1990-1997, 1999-2007, 2008-2019, 2020-2023; year 1998 excluded.",
        out_path=OUT_TAB_MAIN / "table_2_2_korea_vs_peers_windows_long.md",
        round_n=3,
    )

    # Explicit data check requested for the visible 2013 credit jump
    write_kor_credit_diagnostic()

    print(f"Wrote Chapter 2 outputs to: {OUT}")


if __name__ == "__main__":
    main()
