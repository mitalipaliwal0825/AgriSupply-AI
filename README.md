# AI-Driven Agricultural Supply Chain Optimization

A third-year B.Tech CSE mini project demonstrating demand and spoilage-rate regression, transparent inventory calculations, and an interactive Streamlit dashboard.

> **Important limitation:** The supplied dataset has 300 synthetic records. Metrics describe a held-out split of generated data only and do not establish real-world forecasting performance. Recommendations use illustrative rules; this project does not mathematically optimise routes or total cost.

## Features
- Validates dataset schema, missing values, duplicate records, ranges, and categories.
- Compares Linear Regression, Decision Tree, Random Forest, and a mean baseline for demand and spoilage.
- Uses one-hot encoding for crop and region, 5-fold CV on training data, and a fixed 80/20 hold-out split.
- Selects the candidate with lowest training-partition CV MAE and saves the selected model pipelines.
- Estimates target stock, wastage, usable supply, shortage, surplus, and procurement quantity.
- Dashboard charts and scenario-based recommendations.
- Automated tests and reproducible reports/plots.

## Project structure
```text
AI_Agriculture_Supply_Chain/
├── app.py
├── train_model.py
├── analyze_data.py
├── requirements.txt
├── data/agriculture_supply_chain.csv
├── models/demand_model.pkl
├── models/spoilage_model.pkl
├── src/data_validation.py
├── src/model_utils.py
├── src/decision_engine.py
├── tests/test_project.py
└── reports/
    ├── model_evaluation.json
    ├── model_comparison.csv
    ├── data_quality_report.json
    └── figures/
```

## Setup (macOS/Linux)
Run these commands from this project folder:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python train_model.py
python analyze_data.py
python -m pytest -q
streamlit run app.py
```

## Setup (Windows PowerShell)
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python train_model.py
python analyze_data.py
python -m pytest -q
streamlit run app.py
```

Streamlit prints a local address in the terminal; open that address in a browser. The models are not retrained when the dashboard starts. Run `python train_model.py` only when retraining is wanted.

## Methodology
- The CSV has 300 synthetic rows and 12 columns.
- `demand`, `spoilage_rate`, and `wastage` are not model input features. `wastage` is derived/related to supply and spoilage and is excluded to reduce leakage risk.
- Current input features are crop, region, month, temperature, rainfall, supply, distance, transport cost, and storage days. Supply and transport cost may not be available at every real demand forecast cutoff; reconsider them before production use.
- Crop and region are one-hot encoded within the saved scikit-learn pipeline. Unseen categories are tolerated by the encoder.
- Model selection uses cross-validation MAE on the training partition. The test split is held out for final metrics. With only 300 synthetic rows and one split, these results are illustrative.

## Decision formulas
- Target stock = predicted demand × (1 + safety-stock percentage / 100).
- Expected wastage = gross supply × predicted spoilage rate.
- Expected usable supply = gross supply − expected wastage.
- Shortage = max(0, target stock − expected usable supply).
- Surplus = max(0, expected usable supply − target stock).
- Suggested procurement = estimated shortage.

Inventory (85% / 125%), spoilage (10% / 20%), and transport distance (300 km) thresholds are illustrative assumptions, not industry standards. Transport cost is displayed as an input; no cost minimisation or route optimisation is performed.

## Reports
- `reports/model_comparison.csv`: per-algorithm train/test metrics and CV MAE.
- `reports/model_evaluation.json`: selected models and caveats.
- `reports/data_quality_report.json`: data-quality summary and descriptive statistics.
- `reports/figures/`: distribution, correlation, and actual-vs-predicted plots.

Metrics: MAE is mean absolute error; RMSE is the square root of mean squared error and penalises larger errors more heavily; R² compares model performance with a mean-prediction baseline and may be negative.

## Tests and known limitations
The test suite checks validation, edge cases, decision arithmetic, model loading/prediction, repeatability, and unseen categories. The current execution environment used for this package did not have Streamlit installed, so a browser-driven visual smoke test could not be run here. Install requirements and run `streamlit run app.py` locally to verify browser rendering.

Other limitations: synthetic data, small sample, a single held-out split, possible forecast-time feature availability issues, no external validation, no live weather/market/sensor/GPS integration, and no mathematical optimiser. Only load trusted `.pkl` model files because Joblib uses pickle-based persistence.
