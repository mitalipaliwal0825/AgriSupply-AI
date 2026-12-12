from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from src.data_validation import load_and_validate
from src.model_utils import FEATURES

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "agriculture_supply_chain.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
CATEGORICAL = ["crop", "region"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]


def build_pipeline(model):
    prep = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("numeric", "passthrough", NUMERIC),
    ])
    return Pipeline([("preprocessor", prep), ("model", model)])


def metric_row(y_true, pred):
    return {"mae": float(mean_absolute_error(y_true, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, pred))),
            "r2": float(r2_score(y_true, pred))}


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "figures").mkdir(parents=True, exist_ok=True)
    df = load_and_validate(DATA_PATH)
    rows, target_summaries = [], {}
    model_factories = {
        "Linear Regression": lambda: LinearRegression(),
        "Decision Tree": lambda: DecisionTreeRegressor(max_depth=8, min_samples_leaf=3, random_state=42),
        "Random Forest": lambda: RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=1),
        "Mean Baseline": lambda: DummyRegressor(strategy="mean"),
    }
    for target, artifact in [("demand", "demand_model.pkl"), ("spoilage_rate", "spoilage_model.pkl")]:
        X, y = df[FEATURES], df[target]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        target_rows = []
        for name, factory in model_factories.items():
            model = build_pipeline(factory())
            # CV is computed only on the training partition; test data is not used for selection.
            if name == "Mean Baseline":
                cv_mae = None
            else:
                cv = KFold(n_splits=5, shuffle=True, random_state=42)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    cv_mae = float(-cross_val_score(model, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error", n_jobs=1).mean())
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            train_metrics = metric_row(y_train, model.predict(X_train))
            test_metrics = metric_row(y_test, pred)
            rec = {"target": target, "algorithm": name, "cv_mae": cv_mae,
                   "train_mae": train_metrics["mae"], "train_rmse": train_metrics["rmse"], "train_r2": train_metrics["r2"],
                   "test_mae": test_metrics["mae"], "test_rmse": test_metrics["rmse"], "test_r2": test_metrics["r2"],
                   "selected": False}
            rows.append(rec); target_rows.append((name, model, rec, pred))
        eligible = [item for item in target_rows if item[0] != "Mean Baseline"]
        selected = min(eligible, key=lambda item: item[2]["cv_mae"])
        selected[2]["selected"] = True
        import joblib
        joblib.dump(selected[1], MODEL_DIR / artifact)
        # Prediction plot uses held-out test data from the selected model.
        _, _, selected_rec, selected_pred = selected
        fig, ax = plt.subplots(figsize=(6.5, 5))
        ax.scatter(y_test, selected_pred, alpha=0.75)
        lo = float(min(y_test.min(), np.min(selected_pred))); hi = float(max(y_test.max(), np.max(selected_pred)))
        ax.plot([lo, hi], [lo, hi], linestyle="--")
        ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
        ax.set_title(f"{target.title()}: selected {selected[0]}")
        fig.tight_layout(); fig.savefig(REPORT_DIR / "figures" / f"{target}_actual_vs_predicted.png", dpi=140); plt.close(fig)
        target_summaries[target] = {"selected_algorithm": selected[0], "selected_test_metrics": {k: selected_rec[k] for k in ("test_mae", "test_rmse", "test_r2")},
            "test_rows": len(y_test), "train_rows": len(y_train)}
    results = pd.DataFrame(rows)
    results.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    report = {"dataset": "data/agriculture_supply_chain.csv", "dataset_type": "synthetic", "records": int(len(df)),
        "columns": int(len(df.columns)), "split": "80/20, random_state=42", "cv": "5-fold shuffled CV on training partition; selection by CV MAE",
        "features": FEATURES, "excluded_columns": ["demand", "spoilage_rate", "wastage"],
        "caveats": ["Synthetic data only; scores do not establish real-world performance.",
                    "Supply and transport cost may not be available at a real demand forecast cutoff.",
                    "Selected models are chosen by cross-validation MAE; the held-out test split is used for final reporting only."],
        "targets": target_summaries, "model_comparison_csv": "reports/model_comparison.csv"}
    (REPORT_DIR / "model_evaluation.json").write_text(json.dumps(report, indent=2))
    # Data quality summary and selected correlations, explicitly descriptive rather than causal.
    quality = {"records": int(len(df)), "columns": int(len(df.columns)), "missing_values": {k:int(v) for k,v in df.isna().sum().items()},
               "exact_duplicate_rows": int(df.duplicated().sum()), "crops": sorted(df.crop.unique().tolist()),
               "regions": sorted(df.region.unique().tolist()), "numeric_summary": df.describe().to_dict(),
               "numeric_correlations": df.select_dtypes(include="number").corr().round(3).to_dict(),
               "dataset_type": "synthetic"}
    (REPORT_DIR / "data_quality_report.json").write_text(json.dumps(quality, indent=2))
    print(results.to_string(index=False))
    print("\nSaved models and reports. Dataset records:", len(df))

if __name__ == "__main__":
    main()
