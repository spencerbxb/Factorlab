# FactorLab — Factor Portfolio Research (Tkinter)

FactorLab is a **local Python research application** for constructing and comparing equity factor portfolios. Its user interface, messages, methodology notes, code comments, and outputs are in **English**.

**Important:** The included offline demo simulates 30 fictional stocks over 132 months (2015–2025). Synthetic data exists to validate the software workflow. **It is not empirical financial evidence.** FactorLab is for research and education, not investment advice.

## Quick start (Windows 10/11)

Install **Python 3.11 or later**, ideally from python.org with *Add Python to PATH* checked. Tkinter is included in standard Windows Python installations.

1. Extract the ZIP file.
2. Open the `FactorLab_English` folder.
3. Double-click `launch_windows.bat` to create a virtual environment, install the dependencies, and start the app.
4. Select **Offline Demo**, then **Run Backtests**.
5. Browse **Analysis** and **Charts**, then select **Export** to save your results.

Alternatively, run these commands in PowerShell from the project directory:

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run.py
```

On Linux, install `python3-tk` if necessary, create a venv and run `python run.py`.

## Features

- Import a **ticker universe CSV** with a `ticker` or `symbol` column. A real historical study must use an accurate historical universe.
- Download **adjusted daily prices** from Yahoo Finance using `yfinance`, then aggregate to monthly prices, or import a prices CSV.
- Fetch **current** Yahoo fundamentals (market cap, approximate book-to-market from 1/PB and ROE proxy), inspect and rank them for *current-only exploratory screening*.
- Import point-in-time **historical fundamentals** with an `available_date` field.
- Screen for **Value**, **Size**, **Profitability**, **Investment** or **Momentum (12–2)**.
- Compare **Equal Weight**, **Market Cap Weight**, and **Factor Strength Weight** (based on percentile-rank scores).
- Set selection percentile, position cap, transaction costs, rebalancing every 1/3/6/12 months, and maximum fundamental age.
- Report annualized return, volatility, Sharpe ratio, maximum drawdown, positive-month share and annual turnover.
- Download monthly FF3 or FF5 factors from the **Kenneth French Data Library**, or import your own factor file.
- Estimate CAPM, FF3 and FF5 regressions with Newey-West HAC errors, and test strategy alpha differences.
- Export CSV returns, weights, transactions, statistics, regressions, PNG charts and JSON research configuration.

## Using the interface

**File:** Import Ticker Universe, Prices, Fundamentals or Factors; Export Research Results; Exit.

**Tools:** Load Synthetic Demo, Run / Compare Strategies, Download French Factors.

**Help:** Methodology and Limitations.

**Tabs:** Data, Portfolios, Analysis, Charts and Logs.

For a real backtest, use the **Data** tab to download or import prices and import time-stamped fundamentals. The **Portfolios** tab lets you select the factor, strategy and trading assumptions. **Run Portfolio Backtests** launches computation on a background thread so the interface remains responsive.

## Input data formats

### Monthly prices (CSV)

Wide form:

```csv
date,AAPL,MSFT
2020-01-31,75.12,169.32
2020-02-28,66.25,159.04
2020-03-31,63.71,153.65
```

Long form is also accepted with `date,ticker,close` columns. Prices should already reflect splits and dividends as appropriate. FactorLab cannot verify whether third-party CSV prices are adjusted.

### Point-in-time fundamentals (CSV)

```csv
available_date,ticker,market_cap,book_to_market,profitability,investment
2020-02-15,AAPL,1400000000000,0.18,0.31,0.09
2020-02-15,MSFT,1300000000000,0.12,0.29,0.07
2020-05-15,AAPL,1500000000000,0.19,0.30,0.11
```

- `available_date` is when the number became **publicly available**, not the period-end of the financial statements.
- `market_cap` must be historical and dated, not today's capitalization.
- `book_to_market` is book equity divided by market equity, normally positive for Value screening.
- `profitability` and `investment` must be defined consistently by the research team. Faithful Fama-French replication requires their published definitions.
- `available_date` and `ticker` are mandatory; the fundamental indicator for the selected factor must be present.
- Missing observations and delisted stocks require explicit treatment; do not fill missing held-asset returns with zero.

**The example numbers above are fictitious. Do not use them as real historical observations.**

### Factor returns (CSV)

Columns: `date,MKT_RF,SMB,HML,RMW,CMA,RF` for FF5, or omit `RMW,CMA` for FF3. Use `YYYY-MM` for dates and enter returns in **percentage points** (`1.5` means 1.5%). FactorLab converts imported factor CSV values to decimals. The official Kenneth French ZIP files are parsed separately.

## Research assumptions and limitations

1. **Point-in-time formation:** Portfolios form using public data available by the end of month `t`; realized returns are measured in month `t+1`. Current Yahoo fundamentals are never used to reconstruct past holdings.
2. **Survivorship bias:** yfinance alone does not reconstruct delisted, failed or formerly included companies. Backtests based on today's tickers are not survivorship-bias-free.
3. **Delisting returns:** A missing held-asset return causes the backtest to stop rather than silently assume 0%. Historical delisting returns must come from a reliable source.
4. **Comparable samples:** Strategy results and alpha difference tests are aligned to a shared set of months.
5. **Trading costs:** Costs are approximated by basis points times absolute changes in weights. Real market impact, short-sale borrowing, spreads and taxes are not modelled.
6. **Momentum:** Signal is `P[t-2] / P[t-12] - 1` using month-end prices; recent observations are deliberately excluded. Record the exact signal definition in any paper.
7. **Factor strength:** Uses percentile ranks rather than raw signal values to avoid negative scores and incomparable numeric scales.
8. **Not an exact Fama-French replication:** These are univariate, long-only portfolios. Published FF factors use specific breakpoints, 2×3 double sorts, long-short combinations and formation conventions.
9. **Inference:** Approximate annualized alpha is `12 × monthly alpha`. Regressions use HAC (Newey-West, 3 lags). Statistical significance alone is not evidence of an economic anomaly, especially after multiple tests.
10. **Currency and robustness:** Compare securities and risk-free rates in compatible currencies; reserve out-of-sample data, check data leakage and document sensitivity to assumptions.

## Project structure

```text
FactorLab_English/
├── run.py                  # Application entry point
├── launch_windows.bat      # Windows installer/launcher
├── factorlab/
│   ├── core.py             # Portfolio selection, backtesting, regression
│   ├── sources.py          # Yahoo, French factors, CSV import
│   ├── demo.py             # Reproducible synthetic dataset
│   └── gui/
│       ├── gui.py          # FactorLabApp assembly and launch entry point
│       ├── ui.py           # Widgets, layout and theme
│       ├── data_actions.py # Import, download and data setup actions
│       ├── analysis.py     # Backtests, charts, results and export
│       ├── runtime.py      # Logging, background work and UI state
│       └── colors.py       # Shared color palette
├── tests/
│   └── test_core.py        # Unit tests
├── requirements.txt
└── README.md
```

Run automated tests:

```powershell
py -m pytest -q
```

## For a publication-quality study

Record dataset provenance and licensing, formation dates, data publication timestamps and historical constituent membership. Consider a professional historical source such as CRSP/Compustat for faithful replication; implement NYSE breakpoints and 2×3 constructions, and report sensitivity to costs, subperiods and out-of-sample testing. **Never use the synthetic demo to report empirical investment results.**
