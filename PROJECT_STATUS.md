# Final Project Status

| Item | Status | Evidence / limitation |
|---|---|---|
| Dataset inspection and validation | Complete | 300 rows, 12 columns; no missing values or exact duplicate rows in the supplied CSV. |
| Data-quality report and EDA | Complete | JSON summary and distribution/correlation plots generated. |
| Training pipeline | Complete and executed | Linear Regression, Decision Tree, Random Forest, and mean baseline compared for both targets. |
| Model selection | Complete and executed | Lowest 5-fold CV MAE among candidate regressors selected on the training partition. |
| Model artifacts | Generated | Selected demand and spoilage pipelines saved under `models/`. |
| Evaluation outputs | Generated | `reports/model_comparison.csv`, `reports/model_evaluation.json`, and prediction plots generated from the training run. |
| Decision engine | Implemented and tested | Explicit formulas, input validation, and rule-based recommendations. |
| Dashboard code | Implemented; browser not verified | Streamlit dashboard includes overview, predictions, dataset insights, and model performance tabs. |
| Automated tests | Passed | 12 passed in 1.76 seconds in the final recorded run. |
| Documentation | Updated | README, report, presentation content, demo script, testing report, and status file included. |
| Real-world validation | Not implemented | Dataset is synthetic; no real farm/market validation is claimed. |
| True mathematical route/cost optimization | Not implemented | Transport suggestions use an illustrative distance threshold only. |

## Current selected model metrics
- Demand — Linear Regression: test MAE 15.547, RMSE 20.065, R² 0.772.
- Spoilage rate — Linear Regression: test MAE 0.02075, RMSE 0.02571, R² 0.770.

These are results from one held-out split of synthetic data, not real-world validation.

## Remaining manual action
Install dependencies in a local virtual environment, run `streamlit run app.py`, and verify the page in a browser. The build environment did not have Streamlit installed, so dashboard launch/visual rendering was not verified here.
