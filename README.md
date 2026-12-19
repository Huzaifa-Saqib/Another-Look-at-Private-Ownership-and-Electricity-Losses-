# Another Look at Private Ownership and Electricity Losses: A Staggered Difference-in-Differences Approach

Code and data for a study of divestiture and electricity transmission and distribution losses in developing countries.

## Files

| File | Description |
|---|---|
| `merge.py` | Cleans and merges the raw data, and creates `main.csv` |
| `main.py` | Runs the analysis and produces the results and graphs |
| `ppi.xlsx` | World Bank Private Participation in Infrastructure (PPI) data |
| `wdi.xlsx` | World Bank World Development Indicators (WDI) data |
| `wgi.csv` | World Bank Worldwide Governance Indicators (WGI) data |
| `main.csv` | Merged dataset created by `merge.py` |

## Requirements

Python 3.14, with these packages:

```
pip install numpy==2.5.3 pandas==2.3.3 openpyxl==3.1.5 statsmodels==0.15.0 linearmodels==7.1 matplotlib==3.11.2 seaborn==0.13.2 csdid==0.4.5 diff-diff==4.1.0
```

## How to run

Keep all files in the same folder, then run:

```
python merge.py
python main.py
```

Graphs open in separate windows. Close each one to continue.

## Methods

- Pooled OLS and two-way fixed effects
- Goodman-Bacon decomposition
- Callaway and Sant'Anna difference-in-differences
- Splits by Control of Corruption and Regulatory Quality
- Robustness check using any private participation

## Data sources

- PPI: https://ppi.worldbank.org/
- WDI: https://databank.worldbank.org/source/world-development-indicators
- WGI: https://www.worldbank.org/en/publication/worldwide-governance-indicators

## DOI - SSRN 
https://doi.org/10.2139/ssrn.7839578
