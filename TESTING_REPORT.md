# Testing Report

## Environment
- Python 3.13.5
- scikit-learn 1.8.0
- NumPy 2.3.5
- pandas 2.2.3
- pytest 9.0.2
- Streamlit: not installed in the execution environment

## Automated tests
Executed from the project root with numerical-library threads limited:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
```

**Actual result: 12 passed in 1.42 seconds.** Tests cover dataset schema and validation, missing required columns, invalid spoilage rates, decision arithmetic, invalid inputs, zero supply/target, model loading and predictions, repeatability, unseen categories, and missing model artifacts.

## Training and reports
- Training script completed successfully for demand and spoilage targets.
- Compared Linear Regression, Decision Tree, Random Forest, and a mean baseline.
- Saved selected pipelines and model comparison results.
- Generated data-quality summary, EDA plots, and held-out actual-versus-predicted plots.
- Dataset: 300 synthetic rows, 12 columns; no missing values or exact duplicate rows found.

## Current selected model metrics
| Target | Selected model | Test MAE | Test RMSE | Test R² |
|---|---|---:|---:|---:|
| Demand | Linear Regression | 15.547 | 20.065 | 0.772 |
| Spoilage rate | Linear Regression | 0.02075 | 0.02571 | 0.770 |

These metrics are measured on one held-out split of synthetic data and do not establish real-world performance.

## Not verified
A browser-based Streamlit smoke test was **not run** because Streamlit is not installed in the current execution environment. Install dependencies using `python -m pip install -r requirements.txt`, then run `streamlit run app.py` and inspect the local page.
