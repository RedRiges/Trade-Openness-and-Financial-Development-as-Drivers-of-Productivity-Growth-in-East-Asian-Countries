# Code and Analysis

This repository contains data, code, and result files for a thesis analysis

No license file is provided. Third-party datasets remain subject to their original source terms.

## Structure

```text
Input_Data/          raw source files, with source links where available
python/              Python scripts for data preparation and main calculations
r/                   R scripts for RQ1 GMM models
var/                 harmonized analysis variables
raw_results/         model outputs and diagnostic files
result_tables/       final thesis tables
appendix_tables/     appendix tables
chapter2_figures/    figures used in the thesis
```

## Setup

Python dependencies are listed in `pyproject.toml`.

```bash
poetry install
```

The R GMM scripts use:

```r
dplyr
tidyr
readxl
stringr
purrr
pdynmc
```

## Main Scripts

Run scripts from the repository root.

```bash
poetry run python python/build_var_pipeline.py
poetry run python python/run_rq1_fe.py
Rscript r/gmm_rq1_main.R
poetry run python python/run_rq2_comparative_fe.py
poetry run python python/run_rq3_mechanism.py
```

The main raw outputs are written to `raw_results/rq1/`, `raw_results/rq2/`, and `raw_results/rq3/`.

## Finance Data

The main finance variable is `var/private_credit_to_gdp.csv`, based on World Bank GFDD private credit to GDP. Main RQ1 and RQ2 specifications use this variable.

The appendix finance extension is built separately:

```bash
poetry run python python/build_appendix_finance_extension.py
poetry run python python/run_rq1_finance_extension_appendix.py
poetry run python python/run_rq2_finance_extension_appendix.py
Rscript r/gmm_rq1_finance_extension_appendix.R
```

The extended appendix proxy is saved as `var/private_credit_to_gdp_appendix_wdi_extended.csv`. It uses WDI Domestic credit to private sector only to extend 2022-2023 movements from the 2021 GFDD anchor

## Results

Final tables and figures are included in:

- `result_tables/`
- `appendix_tables/`
- `chapter2_figures/`

The raw calculation files remain available in `raw_results/`
