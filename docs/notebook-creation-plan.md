# Master Plan — Parallel Python Finance Notebook Creation

This document is the **execution guide** for building the entire `python_finance` curriculum using parallel AI agents defined in `.agent/agents/`.

## Scope & Sources of Truth

Every notebook synthesizes:

1. **Legacy Notebooks & Toolkit** — `notebooks/legacy/` (32 original study notebooks + `risk_kit.py` covering Portfolio Construction, Risk Analytics, ALM, Factor Models, Black-Litterman, and Risk Parity)
2. **Official Library Documentation** — [`NumPy`](https://numpy.org/doc/stable/), [`pandas`](https://pandas.pydata.org/docs/), [`SciPy`](https://docs.scipy.org/doc/scipy/), [`statsmodels`](https://www.statsmodels.org/stable/), [`matplotlib`](https://matplotlib.org/stable/)
3. **Standard Quantitative Finance Theory** — Markowitz MPT, Cornish-Fisher VaR, GBM/CIR stochastic processes, Fama-French factor models, Sharpe Style Analysis, Ledoit-Wolf shrinkage, Black-Litterman, and Equal Risk Contribution (ERC)

---

## Pedagogical Standard: Verbose, Intuitive & Mathematically Rigorous

Every notebook must teach like a senior quantitative researcher mentoring a practitioner—never a terse code dump:

- **Financial Intuition First:** Explain *what* financial problem the method solves and *why* naive approaches fail before writing code.
- **Explicit Math (LaTeX):** Present clean equations (e.g., $\sigma_p = \sqrt{w^\top \Sigma w}$, $\Pi = \delta \Sigma w_{\text{mkt}}$) and map every symbol directly to Python variable names.
- **Deterministic & Self-Contained Offline:** Never rely on missing external CSVs or live network APIs. Generate realistic, seeded synthetic market/factor datasets (`np.random.default_rng(42)`) or load small tracked sample CSVs from `data/sample/`.
- **Clean Vectorized Python & Visualizations:** Prefer vectorized `numpy`/`pandas` operations over Python loops where clear, and include well-labeled `matplotlib` plots (titles, axis labels, legends, gridlines).
- **Common Quant Pitfalls:** Highlight estimation error, look-ahead bias, annualization errors, non-positive-definite covariance matrices, and optimizer convergence checks.
- **2–3 Practice Exercises + Reference Solutions:** Warm-up → Applied → Challenge, each with a starter cell (`# Your code here`), followed by a `---` separator and runnable, verified `## Solutions` (with `assert` / `np.isclose` checks) at the bottom.
- **Deterministic Execution:** Every notebook must run cleanly top-to-bottom offline (`jupyter nbconvert --to notebook --execute --inplace <notebook>.ipynb`) with zero errors.

---

## Parallel Agent Execution Model

### Team Roles (`.agent/agents/`)

| Agent | Spec File | Responsibility |
|---|---|---|
| **Coordinator** | [`.agent/agents/coordinator.md`](../.agent/agents/coordinator.md) | Creates the wave branch from `develop`, splits the module into non-overlapping notebook briefs, dispatches parallel `quant-expert` agents, runs `notebook-reviewer`, updates indexes (`notebooks/README.md`, this plan), and opens the PR into `develop`. |
| **Quant Expert** (×3–4 in parallel) | [`.agent/agents/quant-expert.md`](../.agent/agents/quant-expert.md) | Authors 1–2 assigned notebooks in depth, incorporating legacy references and clean math/code, verifying top-to-bottom execution, and reporting back to the Coordinator. |
| **Notebook Reviewer** | [`.agent/agents/notebook-reviewer.md`](../.agent/agents/notebook-reviewer.md) | Audits finished notebooks for financial intuition, mathematical accuracy, vectorized code quality, reproducible outputs, exercises/solutions, and clean execution before PR creation. |

### Zero-Conflict Parallelism Rules

1. **One Branch per Module Wave:** Always branch from an up-to-date `develop` (e.g., `feat/module-01-returns-and-risk`).
2. **Disjoint File Ownership:** Each parallel `quant-expert` agent writes **only** its assigned `.ipynb` file(s).
3. **Single Index Writer:** Only the **Coordinator** updates shared files (`notebooks/README.md`, `docs/notebook-creation-plan.md`, `README.md`) after all parallel workers finish.
4. **PR per Wave:** Merge each completed, QA-verified module into `develop` via Pull Request (`--base develop`). Once all waves are verified in `develop`, open a release PR from `develop` to the default release branch (`main` / `master`).

---

## Module-by-Module Execution Plan (7 Waves · 25 Notebooks)

### Wave 1 — Module 01: Returns & Risk Analytics (`notebooks/01_returns_and_risk/`)
- **Branch:** `feat/module-01-returns-and-risk`
- **Suggested Parallel Split:** 4 Quant Experts (`01`, `02`, `03`, `04`)

| Status | File | Detailed Topics Covered | Legacy Reference |
|---|---|---|---|
| [ ] | `01_returns_compounding_and_annualization.ipynb` | Simple vs. log returns, multi-period compounding, annualizing returns across frequencies (daily/monthly/quarterly), `pandas` `DatetimeIndex` & `PeriodIndex` | `001- Returns ( indexes).ipynb`, `002- Creating DataFrames and CSV Files ( indexes).ipynb` |
| [ ] | `02_volatility_sharpe_and_drawdowns.ipynb` | Sample vs. population std (`ddof`), $\sqrt{T}$ volatility scaling, excess returns & Sharpe ratio, wealth index, running peaks, drawdown & max drawdown recovery | `004 - DrawDown.ipynb`, `risk_kit.py` |
| [ ] | `03_deviations_from_normality_var_and_cvar.ipynb` | Downside semideviation, skewness & excess kurtosis, Jarque-Bera normality test, Historic VaR, Parametric Gaussian VaR, Cornish-Fisher modified VaR, Conditional VaR (CVaR / Expected Shortfall) | `risk_kit.py` |
| [ ] | `04_building_a_reusable_risk_toolkit.ipynb` | Designing a clean `src/` risk module, type annotations, docstrings, summary statistics tables, unit testing with `assert` / `pytest` | `005 -  Creating Own Modules .ipynb`, `risk_kit.py` |

---

### Wave 2 — Module 02: Modern Portfolio Theory (`notebooks/02_modern_portfolio_theory/`)
- **Branch:** `feat/module-02-modern-portfolio-theory`
- **Suggested Parallel Split:** 4 Quant Experts (`01`, `02`, `03`, `04`)

| Status | File | Detailed Topics Covered | Legacy Reference |
|---|---|---|---|
| [ ] | `01_two_asset_efficient_frontier.ipynb` | Portfolio return $w^\top \mu$, portfolio variance $w^\top \Sigma w$, diversification benefit as correlation $\rho$ varies from $-1$ to $+1$, plotting the 2-asset frontier | `021 - 2 asset - Efficient Frontier.ipynb` |
| [ ] | `02_n_asset_efficient_frontier_optimization.ipynb` | Convex quadratic programming with `scipy.optimize.minimize` (SLSQP), budget constraint $\sum w_i = 1$, long-only bounds $0 \le w_i \le 1$, target-return sweep | `021 - N asset - Efficient Frontier.ipynb` |
| [ ] | `03_max_sharpe_ratio_cml_and_gmv.ipynb` | Maximizing Sharpe ratio (minimizing negative Sharpe), Capital Market Line (CML), Global Minimum Variance (GMV) portfolio, Equal-Weighted (EW) benchmark, why MSR is fragile to $\mu$ estimation error | `023 - Máx Sharpe Ratio - MSR.ipynb`, `024 - Finding  Máx Sharpe Ratio .ipynb`, `025 - Global Minimun Variance Portifolio.ipynb` |
| [ ] | `04_limits_of_diversification_and_regime_correlations.ipynb` | Building cap-weighted market indices, rolling volatility & average pairwise correlation, why correlations spike during crashes (diversification fails when needed most) | `031 - Limits of Diversification.ipynb`, `032 - Limits of Diversification pt 2.ipynb` |

---

### Wave 3 — Module 03: Dynamic Risk & Monte Carlo Simulation (`notebooks/03_risk_management_and_simulation/`)
- **Branch:** `feat/module-03-risk-management-and-simulation`
- **Suggested Parallel Split:** 3 Quant Experts (`01`, `02`, `03`)

| Status | File | Detailed Topics Covered | Legacy Reference |
|---|---|---|---|
| [ ] | `01_random_walks_gbm_and_monte_carlo.ipynb` | Discrete random walks, Geometric Brownian Motion (GBM) SDE & exact discretization, vectorized Monte Carlo paths, terminal wealth histograms & quantiles | `034- - Random Walks and Monte Carlo Simulation.ipynb`, `035 - ipywidgets.ipynb` |
| [ ] | `02_cppi_and_drawdown_constraints.ipynb` | Static vs. dynamic hedging, CPPI mechanics (floor, cushion, risky allocation $m \times \text{cushion}$), dynamic trailing peak drawdown floor, comparing unprotected vs. CPPI paths | `033 - DrawnDown Constraints.ipynb` |
| [ ] | `03_calibrating_dynamic_risk_strategies.ipynb` | Monte Carlo calibration of CPPI multiplier $m$ and floor %, gap risk & floor violations, terminal wealth summary statistics (mean, median, prob. of breach, expected shortfall) | `036 - Designing and Calibrating CPPI strategies.ipynb` |

---

### Wave 4 — Module 04: Fixed Income, Liabilities & ALM (`notebooks/04_fixed_income_and_alm/`)
- **Branch:** `feat/module-04-fixed-income-and-alm`
- **Suggested Parallel Split:** 3 Quant Experts (`01–02`, `03–04`, `05`)

| Status | File | Detailed Topics Covered | Legacy Reference |
|---|---|---|---|
| [ ] | `01_present_value_of_liabilities_and_funding_ratio.ipynb` | Discount curves, Present Value of future liabilities, Funding Ratio ($A_t / L_t$), interest-rate sensitivity of assets vs. liabilities | `041 - Present Value of liabilities and Funding Ratio.ipynb` |
| [ ] | `02_cir_interest_rate_model_and_hedging.ipynb` | Cox-Ingersoll-Ross (CIR) mean-reverting short-rate process $dr_t = a(b - r_t)dt + \sigma \sqrt{r_t} dW_t$, instantaneous vs. annualized rates, analytical zero-coupon bond pricing, liability hedging | `042 - CIR Model to simulate Changes in Interest Rates and Liability Hedging.ipynb` |
| [ ] | `03_bond_pricing_and_duration_matching_ghp.ipynb` | Coupon-bearing bond cash flows, yield-to-maturity pricing, Macaulay & Modified duration, constructing a Goal-Hedging Portfolio (GHP) by matching durations | `043- GHP Constructino with Duration Matching.ipynb` |
| [ ] | `04_monte_carlo_coupon_bonds_with_cir.ipynb` | Simulating coupon-bearing bond total returns under stochastic CIR interest rates, evaluating hedging error of cash vs. zero-coupon vs. duration-matched coupon bonds | `044- Monte Carlo Simulation of Coupon-Bearing Bonds using CIR.ipynb` |
| [ ] | `05_naive_and_dynamic_risk_budgeting_psp_ghp.ipynb` | Combining Performance-Seeking (PSP) and Goal-Hedging (GHP) building blocks: Fixed-Mix, Glidepath, Floor (CPPI with ZC bond floor), and Max-Drawdown allocators | `045 - Naive Risk Budget Between PSP & GHP.ipynb`, `46 - Dynamic Risk Budgeting.ipynb` |

---

### Wave 5 — Module 05: Factor Models & Style Analysis (`notebooks/05_factor_models_and_style_analysis/`)
- **Branch:** `feat/module-05-factor-models-and-style-analysis`
- **Suggested Parallel Split:** 3 Quant Experts (`01`, `02`, `03`)

| Status | File | Detailed Topics Covered | Legacy Reference |
|---|---|---|---|
| [ ] | `01_capm_and_fama_french_factor_models.ipynb` | Single-factor CAPM regression, Fama-French 3-Factor (Market, Size SMB, Value HML) regression via `statsmodels.OLS`, interpreting $\alpha$, factor loadings ($\beta$), $t$-stats, and $R^2$ | `01.01 - Factor Analysis using the CAPM and Fama-French Factors models.ipynb` |
| [ ] | `02_sharpe_style_analysis.ipynb` | Returns-based Style Analysis (RBSA), constrained quadratic optimization ($w_i \ge 0, \sum w_i = 1$) minimizing tracking error variance, detecting manager style drift | `01.02 - Sharpe Style Analysis.ipynb` |
| [ ] | `03_equal_weight_vs_cap_weight_backtesting.ipynb` | Cap-Weighted (CW) vs. Equal-Weighted (EW) vs. Tethered EW portfolios, rolling backtest engine without look-ahead bias, performance & turnover attribution | `01.03 - Comparing EW and CapWeighted Portfolios.ipynb`, `01.04 - Backtesting EW vs CW.ipynb`, `01.05 - Graded test.ipynb` |

---

### Wave 6 — Module 06: Covariance Estimation & Black-Litterman (`notebooks/06_covariance_and_black_litterman/`)
- **Branch:** `feat/module-06-covariance-and-black-litterman`
- **Suggested Parallel Split:** 3 Quant Experts (`01`, `02`, `03`)

| Status | File | Detailed Topics Covered | Legacy Reference |
|---|---|---|---|
| [ ] | `01_estimating_expected_returns_and_covariance.ipynb` | Curse of dimensionality in $\hat{\mu}$ and $\hat{\Sigma}$, eigenvalue dispersion & condition numbers, in-sample vs. out-of-sample backtest of sample GMV/MSR | `02.01 - Estimating Covariance and Expected Returns.ipynb`, `02.02 - Graded Test .ipynb` |
| [ ] | `02_covariance_shrinkage_and_factor_estimators.ipynb` | Constant Correlation (Elton-Gruber) estimator, Ledoit-Wolf linear shrinkage ($\delta F + (1-\delta) S$), factor-model covariance, out-of-sample volatility & Sharpe comparison | `02.01 - Estimating Covariance and Expected Returns.ipynb`, `02.02 - Graded Test .ipynb` |
| [ ] | `03_black_litterman_portfolio_allocation.ipynb` | Reverse optimization for implied equilibrium returns ($\Pi = \delta \Sigma w_{\text{mkt}}$), encoding absolute & relative investor views ($P, Q, \Omega$, He-Litterman proportional variance), posterior returns & optimal weights | `03.01 - Black Litterman.ipynb`, `03.01 - Test 3.ipynb` |

---

### Wave 7 — Module 07: Risk Parity & Portfolio Construction (`notebooks/07_risk_parity_and_allocation/`)
- **Branch:** `feat/module-07-risk-parity-and-allocation`
- **Suggested Parallel Split:** 3 Quant Experts (`01`, `02`, `03`)

| Status | File | Detailed Topics Covered | Legacy Reference |
|---|---|---|---|
| [ ] | `01_marginal_and_total_risk_contributions.ipynb` | Euler decomposition of portfolio volatility, Marginal Contribution to Risk ($\frac{\partial \sigma_p}{\partial w_i}$), Total & Percentage Risk Contributions, why 60/40 is ~90% equity risk | `04.01- Risk Contributions and Risk Parity.ipynb` |
| [ ] | `02_equal_risk_contribution_risk_parity.ipynb` | Formulating and solving the Equal Risk Contribution (ERC) optimization problem, arbitrary target risk-budget portfolios, comparing weight vs. risk allocations | `04.01- Risk Contributions and Risk Parity.ipynb`, `04.01- Graded Test.ipynb` |
| [ ] | `03_comparing_portfolio_construction_frameworks.ipynb` | Full out-of-sample walk-forward comparison of EW, CW, GMV (sample & shrinkage), MSR, Black-Litterman, and ERC Risk Parity across Sharpe, max drawdown, turnover, and effective $N$ | All modules & `04.01- Graded Test.ipynb` |
