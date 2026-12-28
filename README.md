# Python Finance — Quantitative Portfolio Management & Risk Analytics

A structured, hands-on repository for learning and mastering **Quantitative Finance & Portfolio Management in Python** through executable **Jupyter Notebooks** and a clean, testable Python toolkit (`src/`).

Every notebook focuses on a specific financial concept or quantitative method—combining intuitive financial motivation, mathematical formulations, progressive runnable Python examples (`numpy`, `pandas`, `scipy`, `statsmodels`, `matplotlib`), and **2–3 practice exercises** (with verified reference solutions).

- **Primary References:** [EDHEC-Risk Institute — Investment Management with Python](https://www.edhec.edu/) · [NumPy Documentation](https://numpy.org/doc/stable/) · [pandas Documentation](https://pandas.pydata.org/docs/) · [SciPy Optimize & Stats](https://docs.scipy.org/doc/scipy/)

---

## Curriculum Overview

The curriculum is organized into **7 sequential modules (25 notebooks)** under [`notebooks/`](notebooks/README.md). See [`docs/curriculum.md`](docs/curriculum.md) for the full syllabus and [`docs/notebook-creation-plan.md`](docs/notebook-creation-plan.md) for the parallel execution plan.

| Module | Directory | Core Topics |
|---|---|---|
| **01. Returns & Risk Analytics** | `notebooks/01_returns_and_risk/` | Simple vs. log returns, compounding & annualization, volatility, wealth index & drawdowns, skewness/kurtosis & non-normality, VaR (Historic, Gaussian, Cornish-Fisher) & CVaR, Sharpe ratio |
| **02. Modern Portfolio Theory** | `notebooks/02_modern_portfolio_theory/` | 2-asset & N-asset efficient frontier, quadratic optimization (`scipy.optimize`), Maximum Sharpe Ratio (MSR) & Capital Market Line, Global Minimum Variance (GMV), limits of diversification & correlation spikes |
| **03. Dynamic Risk & Simulation** | `notebooks/03_risk_management_and_simulation/` | Drawdown constraints, Geometric Brownian Motion (GBM) & Monte Carlo simulation, interactive parameter exploration, CPPI (Constant Proportion Portfolio Insurance) design & calibration |
| **04. Fixed Income & ALM** | `notebooks/04_fixed_income_and_alm/` | Discounting, Present Value of liabilities & funding ratio, Cox-Ingersoll-Ross (CIR) short-rate model, bond pricing & Macaulay duration matching (GHP), coupon-bearing bond Monte Carlo, naive & dynamic PSP/GHP risk budgeting |
| **05. Factor Models & Style Analysis** | `notebooks/05_factor_models_and_style_analysis/` | CAPM & Fama-French multi-factor regression (`statsmodels`), Sharpe Style Analysis (constrained regression), Equal-Weighted (EW) vs. Cap-Weighted (CW) portfolios & backtesting |
| **06. Covariance & Black-Litterman** | `notebooks/06_covariance_and_black_litterman/` | Parameter estimation error, covariance estimators (sample, constant correlation, Ledoit-Wolf shrinkage), Black-Litterman model (implied equilibrium returns, investor views, posterior weights) |
| **07. Risk Parity & Allocation** | `notebooks/07_risk_parity_and_allocation/` | Marginal & total risk contributions, Equal Risk Contribution (ERC / Risk Parity) optimization, comparing EW, CW, GMV, MSR, and Risk Parity portfolios |

> **Legacy Notebooks:** The original 32 exploratory study notebooks and `risk_kit.py` from the initial repository upload are preserved in `notebooks/legacy/` and are being progressively refactored into the modular curriculum above.

---

## Standard Notebook Structure

Every lesson notebook follows the guidelines in [`docs/notebook-template-guide.md`](docs/notebook-template-guide.md):

1. **Title, Learning Objectives & References** — Financial motivation, key takeaways, and authoritative library/theory links.
2. **Financial Intuition & Mathematical Formulation** — Clear Markdown explanation of *why* the concept matters and the math behind it.
3. **Guided Python Implementation** — Progressive, vectorized, deterministic code cells from scratch to reusable functions.
4. **Common Pitfalls & Quantitative Best Practices** — Estimation error, look-ahead bias, annualization mistakes, and numerical stability.
5. **Practice Exercises (2–3 per notebook)** — Hands-on quantitative prompts with starter cells and verified reference solutions at the end.

---

## Repository Folder Structure

```text
python_finance/
├── data/
│   ├── sample/                                    # Small tracked sample datasets (returns, factors, yields)
│   └── output/                                    # Git-ignored scratch outputs generated while running notebooks
├── docs/
│   ├── curriculum.md                              # Full 7-module syllabus mapped to legacy notebooks & references
│   ├── notebook-creation-plan.md                  # Parallel agent execution plan (7 waves, 25 notebooks)
│   ├── notebook-template-guide.md                 # Standard anatomy for every quant lesson notebook
│   └── git-workflow.md                            # Branching & Pull Request workflow (main / develop / feature)
├── notebooks/
│   ├── 01_returns_and_risk/
│   ├── 02_modern_portfolio_theory/
│   ├── 03_risk_management_and_simulation/
│   ├── 04_fixed_income_and_alm/
│   ├── 05_factor_models_and_style_analysis/
│   ├── 06_covariance_and_black_litterman/
│   ├── 07_risk_parity_and_allocation/
│   ├── legacy/                                    # Original 32 notebooks + risk_kit.py kept for migration reference
│   └── README.md
├── src/                                           # Reusable, tested quantitative finance helper modules
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Create a Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
*(Or with `uv`: `uv venv && source .venv/bin/activate && uv pip install -r requirements.txt`.)*

### 2. Launch JupyterLab
```bash
jupyter lab
```
Open any notebook under `notebooks/` and run cells top-to-bottom.

### 3. Verify a Notebook Executes Cleanly
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/<module>/<notebook>.ipynb
```

---

## Git Workflow

This repository follows a two-branch model documented in [`docs/git-workflow.md`](docs/git-workflow.md):

- **`main` (or `master`)** — Stable, verified branch (last deployed/released state).
- **`develop`** — Active integration branch.
- **Feature branches** — Always branched from `develop` and merged back into `develop` via Pull Request. Once everything in `develop` is verified, open a Pull Request from `develop` into the default release branch.
