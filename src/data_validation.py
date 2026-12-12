from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = [
    "crop", "region", "month", "temperature", "rainfall", "demand", "supply",
    "distance_km", "transport_cost", "storage_days", "spoilage_rate", "wastage",
]
NUMERIC_COLUMNS = [c for c in REQUIRED_COLUMNS if c not in ("crop", "region")]


def load_and_validate(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("Dataset contains no records.")
    if df[REQUIRED_COLUMNS].isna().any().any():
        cols = df[REQUIRED_COLUMNS].columns[df[REQUIRED_COLUMNS].isna().any()].tolist()
        raise ValueError(f"Missing values found in: {', '.join(cols)}")
    if df.duplicated(subset=REQUIRED_COLUMNS).any():
        raise ValueError("Dataset contains exact duplicate records.")
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise")
    if not df["month"].between(1, 12).all():
        raise ValueError("month must be between 1 and 12.")
    for col in ["temperature", "rainfall", "demand", "supply", "distance_km", "transport_cost", "storage_days", "wastage"]:
        if (df[col] < 0).any() and col != "temperature":
            raise ValueError(f"{col} cannot contain negative values.")
    if not df["spoilage_rate"].between(0, 1).all():
        raise ValueError("spoilage_rate must be between 0 and 1.")
    if (df["crop"].astype(str).str.strip() == "").any() or (df["region"].astype(str).str.strip() == "").any():
        raise ValueError("crop and region cannot be blank.")
    return df
