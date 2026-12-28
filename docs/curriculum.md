# Python Finance Curriculum Syllabus

This syllabus maps every planned lesson notebook (**7 modules, 25 notebooks**) to:
1. Core quantitative finance theory & official library documentation ([NumPy](https://numpy.org/doc/stable/), [pandas](https://pandas.pydata.org/docs/), [SciPy](https://docs.scipy.org/doc/scipy/), [statsmodels](https://www.statsmodels.org/stable/))
2. Legacy notebooks and `risk_kit.py` functions in `notebooks/legacy/` to modernize, translate/polish into clean English, and verify offline

For the full parallel execution plan, detailed subtopics, and progress tracking, see [`docs/notebook-creation-plan.md`](notebook-creation-plan.md).

Every notebook includes **verbose financial intuition & mathematical formulas (LaTeX)**, **progressive runnable Python implementations**, **common quantitative pitfalls**, and **2–3 practice exercises with verified solutions**.

---

## Module 01 — Returns & Risk Analytics (`notebooks/01_returns_and_risk/`)

| # | Planned Notebook | Core Libraries & Concepts | Legacy Reference |
|---|---|---|---|
| 01 | `01_returns_compounding_and_annualization.ipynb` | `pandas`, `numpy` — simple vs. log returns, compounding, annualization, date indexing | `001- Returns ( indexes).ipynb`, `002- Creating DataFrames and CSV Files ( indexes).ipynb` |
| 02 | `02_volatility_sharpe_and_drawdowns.ipynb` | `pandas`, `numpy`, `matplotlib` — volatility, annualization, Sharpe ratio, wealth index, peaks & drawdowns | `004 - DrawDown.ipynb`, `risk_kit.py` (`annualize_vol`, `sharpe_ratio`, `drawdown`) |
| 03 | `03_deviations_from_normality_var_and_cvar.ipynb` | `scipy.stats` — semideviation, skewness, kurtosis, Jarque-Bera test, Historic/Gaussian/Cornish-Fisher VaR, CVaR | `risk_kit.py` (`neg_semideviation`, `skewness`, `kurtosis`, `is_normal`, `var_*`, `cvar_historic`) |
| 04 | `04_building_a_reusable_risk_toolkit.ipynb` | Modular Python (`src/`), `pathlib`, type hints, docstrings, unit-testing risk metrics | `005 -  Creating Own Modules .ipynb`, `risk_kit.py` (`summary_stats`) |

---

## Module 02 — Modern Portfolio Theory (`notebooks/02_modern_portfolio_theory/`)

| # | Planned Notebook | Core Libraries & Concepts | Legacy Reference |
|---|---|---|---|
| 01 | `01_two_asset_efficient_frontier.ipynb` | `numpy`, `matplotlib` — portfolio return/variance, correlation effect, 2-asset frontier geometry | `021 - 2 asset - Efficient Frontier.ipynb` |
| 02 | `02_n_asset_efficient_frontier_optimization.ipynb` | `scipy.optimize.minimize` (SLSQP) — quadratic optimization, long-only & budget constraints, N-asset frontier | `021 - N asset - Efficient Frontier.ipynb`, `risk_kit.py` (`minimize_vol`, `optimal_weights`, `plot_ef`) |
| 03 | `03_max_sharpe_ratio_cml_and_gmv.ipynb` | `scipy.optimize` — tangency portfolio (MSR), Capital Market Line (CML), Global Minimum Variance (GMV) & why GMV avoids return estimation error | `023 - Máx Sharpe Ratio - MSR.ipynb`, `024 - Finding  Máx Sharpe Ratio .ipynb`, `025 - Global Minimun Variance Portifolio.ipynb` |
| 04 | `04_limits_of_diversification_and_regime_correlations.ipynb` | `pandas` rolling windows — cap-weighted market indices, average pairwise correlations, correlation spikes during market drawdowns | `031 - Limits of Diversification.ipynb`, `032 - Limits of Diversification pt 2.ipynb` |

---

## Module 03 — Dynamic Risk & Monte Carlo Simulation (`notebooks/03_risk_management_and_simulation/`)

| # | Planned Notebook | Core Libraries & Concepts | Legacy Reference |
|---|---|---|---|
| 01 | `01_random_walks_gbm_and_monte_carlo.ipynb` | `numpy.random.default_rng` — Geometric Brownian Motion (GBM), log-normal terminal wealth, vectorized Monte Carlo simulation | `034- - Random Walks and Monte Carlo Simulation.ipynb`, `035 - ipywidgets.ipynb`, `risk_kit.py` (`gbm`) |
| 02 | `02_cppi_and_drawdown_constraints.ipynb` | Dynamic allocation — Constant Proportion Portfolio Insurance (CPPI), cushion, multiplier $m$, floor & trailing drawdown constraints | `033 - DrawnDown Constraints.ipynb`, `risk_kit.py` (`run_cppi`) |
| 03 | `03_calibrating_dynamic_risk_strategies.ipynb` | Simulation stress testing — gap risk, floor violations, terminal wealth distributions, calibrating $m$ and floor parameters | `036 - Designing and Calibrating CPPI strategies.ipynb`, `risk_kit.py` (`terminal_values`, `terminal_stats`) |

---

## Module 04 — Fixed Income, Liabilities & ALM (`notebooks/04_fixed_income_and_alm/`)

| # | Planned Notebook | Core Libraries & Concepts | Legacy Reference |
|---|---|---|---|
| 01 | `01_present_value_of_liabilities_and_funding_ratio.ipynb` | Time value of money — discount factors, Present Value of liabilities, Funding Ratio, cash vs. zero-coupon bond hedging | `041 - Present Value of liabilities and Funding Ratio.ipynb`, `risk_kit.py` (`discount`, `pv`, `funding_ratio`) |
| 02 | `02_cir_interest_rate_model_and_hedging.ipynb` | Stochastic interest rates — Cox-Ingersoll-Ross (CIR) model, analytical zero-coupon bond pricing, liability hedging | `042 - CIR Model to simulate Changes in Interest Rates and Liability Hedging.ipynb`, `risk_kit.py` (`cir`, `inst_to_ann`, `ann_to_inst`) |
| 03 | `03_bond_pricing_and_duration_matching_ghp.ipynb` | Fixed income mechanics — coupon bond cash flows, bond pricing, Macaulay duration, Goal-Hedging Portfolio (GHP) via duration matching | `043- GHP Constructino with Duration Matching.ipynb`, `risk_kit.py` (`bond_cash_flows`, `bond_price`, `macaulay_duration`, `match_durations`) |
| 04 | `04_monte_carlo_coupon_bonds_with_cir.ipynb` | Integrated simulation — bond total returns under simulated CIR rate paths, comparing cash vs. duration-matched bonds | `044- Monte Carlo Simulation of Coupon-Bearing Bonds using CIR.ipynb`, `risk_kit.py` (`bond_total_return`) |
| 05 | `05_naive_and_dynamic_risk_budgeting_psp_ghp.ipynb` | Liability-Driven Investing (LDI) — Performance-Seeking Portfolio (PSP) vs. GHP, fixed-mix, glidepath, floor & drawdown allocators | `045 - Naive Risk Budget Between PSP & GHP.ipynb`, `46 - Dynamic Risk Budgeting.ipynb`, `risk_kit.py` (`bt_mix`, `*_allocator`) |

---

## Module 05 — Factor Models & Style Analysis (`notebooks/05_factor_models_and_style_analysis/`)

| # | Planned Notebook | Core Libraries & Concepts | Legacy Reference |
|---|---|---|---|
| 01 | `01_capm_and_fama_french_factor_models.ipynb` | `statsmodels.api.OLS` — CAPM ($\alpha, \beta$), Fama-French 3-Factor (Mkt-RF, SMB, HML) & 5-Factor decomposition, $R^2$ & $t$-stats | `01.01 - Factor Analysis using the CAPM and Fama-French Factors models.ipynb` |
| 02 | `02_sharpe_style_analysis.ipynb` | `scipy.optimize.minimize` — returns-based Sharpe Style Analysis, non-negative weights summing to 1, style drift & tracking error | `01.02 - Sharpe Style Analysis.ipynb` |
| 03 | `03_equal_weight_vs_cap_weight_backtesting.ipynb` | Portfolio weighting schemes — Cap-Weighted (CW) vs. Equal-Weighted (EW), tethered EW, rolling-window backtesting & turnover | `01.03 - Comparing EW and CapWeighted Portfolios.ipynb`, `01.04 - Backtesting EW vs CW.ipynb`, `01.05 - Graded test.ipynb` |

---

## Module 06 — Covariance Estimation & Black-Litterman (`notebooks/06_covariance_and_black_litterman/`)

| # | Planned Notebook | Core Libraries & Concepts | Legacy Reference |
|---|---|---|---|
| 01 | `01_estimating_expected_returns_and_covariance.ipynb` | Estimation risk — why sample means & sample covariance fail out-of-sample, condition numbers, rolling backtest comparison | `02.01 - Estimating Covariance and Expected Returns.ipynb`, `02.02 - Graded Test .ipynb` |
| 02 | `02_covariance_shrinkage_and_factor_estimators.ipynb` | Robust covariance — constant correlation (Elton-Gruber), Ledoit-Wolf shrinkage, single-factor / PCA covariance & GMV backtests | `02.01 - Estimating Covariance and Expected Returns.ipynb`, `02.02 - Graded Test .ipynb` |
| 03 | `03_black_litterman_portfolio_allocation.ipynb` | Bayesian portfolio allocation — reverse optimization ($\Pi = \delta \Sigma w_{mkt}$), absolute & relative views ($P, Q, \Omega$), He-Litterman posterior returns & weights | `03.01 - Black Litterman.ipynb`, `03.01 - Test 3.ipynb` |

---

## Module 07 — Risk Parity & Portfolio Construction (`notebooks/07_risk_parity_and_allocation/`)

| # | Planned Notebook | Core Libraries & Concepts | Legacy Reference |
|---|---|---|---|
| 01 | `01_marginal_and_total_risk_contributions.ipynb` | Risk decomposition — Euler's theorem, Marginal Contribution to Risk (MCR), Total Risk Contribution (TRC), percentage risk budgets | `04.01- Risk Contributions and Risk Parity.ipynb` |
| 02 | `02_equal_risk_contribution_risk_parity.ipynb` | `scipy.optimize` — Equal Risk Contribution (ERC / Risk Parity) optimization, target risk-budget portfolios, sensitivity to correlation | `04.01- Risk Contributions and Risk Parity.ipynb`, `04.01- Graded Test.ipynb` |
| 03 | `03_comparing_portfolio_construction_frameworks.ipynb` | Capstone synthesis — head-to-head out-of-sample backtest of EW, CW, GMV, MSR, Black-Litterman, and Risk Parity (Sharpe, drawdown, turnover, risk concentration) | All modules & `04.01- Graded Test.ipynb` |
