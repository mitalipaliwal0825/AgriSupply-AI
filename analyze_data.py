"""Create descriptive EDA plots and a data-quality summary for the synthetic dataset."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from src.data_validation import load_and_validate
ROOT = Path(__file__).resolve().parent

def main():
    df = load_and_validate(ROOT / "data" / "agriculture_supply_chain.csv")
    out = ROOT / "reports" / "figures"; out.mkdir(parents=True, exist_ok=True)
    for col, filename, title in [
        ("demand", "demand_distribution.png", "Demand distribution (synthetic data)"),
        ("spoilage_rate", "spoilage_distribution.png", "Spoilage-rate distribution (synthetic data)"),
        ("storage_days", "storage_distribution.png", "Storage duration distribution (synthetic data)"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 4)); ax.hist(df[col], bins=18, edgecolor="black")
        ax.set_title(title); ax.set_xlabel(col); ax.set_ylabel("Record count")
        fig.tight_layout(); fig.savefig(out / filename, dpi=140); plt.close(fig)
    corr = df.select_dtypes(include="number").corr()
    fig, ax = plt.subplots(figsize=(9, 7)); im = ax.imshow(corr, aspect="auto", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=70, ha="right")
    ax.set_yticks(range(len(corr.index)), corr.index); fig.colorbar(im, ax=ax, label="Pearson correlation")
    ax.set_title("Numeric feature correlations (descriptive only)"); fig.tight_layout()
    fig.savefig(out / "numeric_correlation_matrix.png", dpi=140); plt.close(fig)
    report = {"dataset_type":"synthetic", "shape":[int(df.shape[0]),int(df.shape[1])],
        "missing_values":{k:int(v) for k,v in df.isna().sum().items()}, "exact_duplicate_rows":int(df.duplicated().sum()),
        "categorical_values":{"crop":sorted(df.crop.unique().tolist()),"region":sorted(df.region.unique().tolist())},
        "numeric_summary":df.describe().round(3).to_dict(), "correlation_matrix":corr.round(3).to_dict(),
        "interpretation_note":"These are descriptive statistics from generated data; correlations do not establish causation or real-world validity."}
    (ROOT / "reports" / "data_quality_report.json").write_text(json.dumps(report, indent=2))
    print(f"EDA complete: {df.shape[0]} rows, {df.shape[1]} columns; plots saved to reports/figures")
if __name__ == "__main__": main()
