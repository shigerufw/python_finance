# Notebook Template & Authoring Guide

Every lesson notebook in `notebooks/` must follow a consistent, deeply explanatory quantitative finance structure so learners can move seamlessly from intuition to mathematical formulation to production-quality Python code.

---

## Naming Convention

- Use zero-padded two-digit prefixes and `snake_case`:
  - `notebooks/<MM>_<module_name>/<NN>_<topic_name>.ipynb`
  - Example: `notebooks/02_modern_portfolio_theory/03_max_sharpe_ratio_cml_and_gmv.ipynb`
- Avoid spaces, accents, or uppercase letters in filenames.

---

## Required Notebook Sections

### 1. Header & Learning Objectives (Markdown)
- `# <NN> — <Topic Title>`
- Short 2–3 sentence introduction explaining **what** financial concept/model is covered and **why** it matters in portfolio management or risk analytics.
- **Learning Objectives** (bullet list of 3–5 concrete takeaways).
- **References** (links to NumPy, pandas, SciPy, statsmodels, or classic finance literature).

### 2. Financial Intuition & Mathematical Formulation (Markdown)
- Be **verbose and deeply explanatory**: explain *why* the method exists, the financial intuition, and the exact mathematical equations using clean LaTeX (`$...$` and `$$...$$`).
- Clearly define every symbol and how it maps to Python variables (e.g., `weights`, `cov_matrix`, `rf_rate`).

### 3. Guided Python Implementation & Visual Analysis (Markdown + Code)
- 3–6 progressive subsections moving from minimal calculation → reusable function → realistic multi-asset / simulation analysis.
- Keep each code cell focused on **one concept** with explanatory prose before/after the cell.
- Use **reproducible seeds** (`rng = np.random.default_rng(42)`) and self-contained synthetic data or tracked `data/sample/` files so notebooks run 100% offline.
- Include clear, labeled `matplotlib` plots (title, axis labels, units/percentages, legend, grid) wherever visual intuition helps (e.g., drawdowns, efficient frontier, Monte Carlo fans, risk contribution bar charts).

### 4. Common Pitfalls & Quantitative Best Practices (Markdown + optional Code)
- Highlight 2–3 frequent quantitative or implementation mistakes (e.g., look-ahead bias, wrong annualization factor, `ddof=0` vs `ddof=1`, unscaled return units, optimizer local minima or missing bounds).
- Show the clean, numerically stable fix.

### 5. Practice Exercises (2–3 Exercises)
- Add a clear `## Practice Exercises` heading.
- Include **2 or 3 exercises** ordered from warm-up to applied challenge:
  - **Exercise 1 (Warm-up):** Direct application of the core formula or function.
  - **Exercise 2 (Applied):** Sensitivity analysis, edge case, or multi-asset comparison.
  - **Exercise 3 (Challenge — recommended):** Mini quantitative research/backtest task.
- Provide a starter code cell (`# Your code here`) under each exercise.

### 6. Solutions (at the bottom of the notebook)
- Add a `## Solutions` section separated by a horizontal rule (`---`) so learners can attempt the exercises first.
- Include clean, working, PEP 8-compliant reference solutions with `assert` / `np.isclose` sanity checks that execute without errors.

### 7. Summary & Next Steps (Markdown)
- 3–5 bullet-point recap of key formulas, functions, and financial takeaways.
- Link to the next notebook in the module.

---

## Execution & Quality Checklist

Before committing any notebook:
- [ ] Runs cleanly top-to-bottom on a fresh kernel with zero errors (`Restart & Run All`) and zero live network dependencies.
- [ ] All random simulations use explicit seeds (`np.random.default_rng(...)`).
- [ ] All code follows PEP 8 (clear variable names, vectorized NumPy/pandas where appropriate, no unused imports).
- [ ] No absolute machine-specific file paths (use `pathlib.Path` relative to the repo or `data/sample/` / `data/output/`).
- [ ] Contains **2–3 exercises** and working, verified **solutions**.
