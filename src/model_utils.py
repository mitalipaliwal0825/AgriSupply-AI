from pathlib import Path
import joblib
import pandas as pd

# These inputs match the features used by the training pipeline. `wastage` is deliberately
# excluded because it is derived from supply and spoilage and could leak target information.
FEATURES = ["crop", "region", "month", "temperature", "rainfall", "supply", "distance_km", "transport_cost", "storage_days"]


def load_models(model_dir: str | Path):
    model_dir = Path(model_dir)
    demand_path = model_dir / "demand_model.pkl"
    spoilage_path = model_dir / "spoilage_model.pkl"
    missing = [str(p) for p in (demand_path, spoilage_path) if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing model file(s): " + ", ".join(missing) + ". Run `python train_model.py` from the project root.")
    # Only load model artifacts created by this trusted project/training process.
    return joblib.load(demand_path), joblib.load(spoilage_path)


def predict(demand_model, spoilage_model, row: dict):
    frame = pd.DataFrame([{key: row[key] for key in FEATURES}])
    demand = float(demand_model.predict(frame)[0])
    spoilage = float(spoilage_model.predict(frame)[0])
    if not pd.notna(demand) or not pd.notna(spoilage):
        raise ValueError("The model returned a non-finite prediction.")
    demand = max(0.0, demand)
    # Regression models are not intrinsically bounded; the target is a proportion.
    spoilage = min(1.0, max(0.0, spoilage))
    return demand, spoilage
