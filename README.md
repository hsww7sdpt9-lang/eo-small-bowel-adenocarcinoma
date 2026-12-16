# Early-onset small-bowel cancer – analysis code

Analysis code for the preregistered study
"Early-onset small-bowel cancer is rising because of neuroendocrine tumours, not adenocarcinoma:
a preregistered SEER study with international comparison" (Samarin P, Timoshchenko M; submitted).

Preregistration: Open Science Framework, doi:10.17605/OSF.IO/ZFVG4

## Contents
- `code/` – Python scripts (NumPy, pandas, SciPy):
  - `01_seer17_trends.py` – SEER 17 incidence trends (log-linear WLS without joinpoints, 2020 excluded)
  - `02_apc_seer8_H5.py` – age–period–cohort model (SEER 8, 1979–2023) and hypothesis H5
  - `03_ci5_H6.py` – Cancer Incidence in Five Continents replication (H6)
  - `04_registry_trends_H6.py` – Poisson trends for US Cancer Statistics, NORDCAN and the Netherlands Cancer Registry
- `data/ci5/` – derived table of small-intestine and colorectal cancer counts by registry and age group from CI5 volumes VII–XII.
- `expected_output/` – output of script 03 for checking a reproduction.

## SEER data are not included
The SEER Research Data Use Agreement does not permit redistribution of SEER data, including derived tables.
To reproduce scripts 01 and 02, request access to SEER*Stat (www.seer.cancer.gov), build rate sessions in SEER 17 and SEER 8
(November 2025 submission) with the selection below and export the tables to `data/seer17/` and `data/seer8/`.

Selection (details in the Methods of the manuscript): malignant behaviour, microscopically confirmed,
first primary tumour, ages 20–84, death-certificate-only and autopsy cases excluded; age-standardised to the
2000 US standard population.
- Adenocarcinoma: C17.0–C17.9 and C24.1 with ICD-O-3 adenocarcinoma histology codes as listed in the manuscript
- Neuroendocrine tumours: C17.0–C17.9, histology 8240–8249
- Colorectal adenocarcinoma (control): C18.0, C18.2–C18.9, C19.9, C20.9 (appendix excluded)

Joinpoint 6.1.0 settings: log-linear model, up to four joinpoints (five for stage and mortality),
2020 excluded. Results to compare against are in Table 2 of the manuscript.

USCS (CDC WONDER), NORDCAN and Netherlands Cancer Registry data must be downloaded from the sources;
the expected input format for script 04 is `year,age_lo,cases,population`, one row per year and 5-year age group.

## How to run
    pip install numpy pandas scipy
    cd code
    python 01_seer17_trends.py          # needs SEER 17 exports
    python 02_apc_seer8_H5.py           # needs SEER 8 export
    python 03_ci5_H6.py <folder with the CI5 VII-XII zip files>
    python 04_registry_trends_H6.py <csv file>

## License
Code: MIT License. Data remain subject to the terms of the original sources.
