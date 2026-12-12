from pathlib import Path
import json
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="AgriSupply AI", page_icon="🌾", layout="wide")

from src.data_validation import load_and_validate
from src.model_utils import load_models, predict
from src.decision_engine import calculate_recommendations

st.title("🌾 AI-Driven Agricultural Supply Chain Optimization")
st.caption("B.Tech CSE mini project · Machine-learning predictions with explainable, rule-based recommendations")
st.warning("Academic prototype only. The dataset is synthetic, and outputs are not validated for real procurement decisions.")

try:
    data = load_and_validate(ROOT / "data" / "agriculture_supply_chain.csv")
except Exception as exc:
    st.error(f"Dataset could not be loaded: {exc}")
    st.stop()
try:
    demand_model, spoilage_model = load_models(ROOT / "models")
except Exception as exc:
    st.error(f"Models could not be loaded: {exc}")
    st.stop()

with st.sidebar:
    st.header("Scenario inputs")
    crop = st.selectbox("Crop", sorted(data.crop.unique()))
    region = st.selectbox("Region", sorted(data.region.unique()))
    month = st.slider("Month", 1, 12, 6, help="1 = January, 12 = December")
    temperature = st.number_input("Temperature (°C)", -30.0, 60.0, 28.0, help="Illustrative scenario input")
    rainfall = st.number_input("Rainfall (mm)", 0.0, 2000.0, 80.0)
    supply = st.number_input("Available supply (units)", 0.0, 1_000_000.0, 130.0)
    distance = st.number_input("Transport distance (km)", 0.0, 100_000.0, 120.0)
    transport_cost = st.number_input("Transport cost (assumed currency units)", 0.0, 100_000_000.0, 300.0)
    storage_days = st.slider("Expected storage days", 0, 365, 5)
    safety_pct = st.slider("Safety-stock buffer (%)", 0, 100, 10)
    run = st.button("Run AI analysis", type="primary", use_container_width=True)

row = {"crop": crop, "region": region, "month": month, "temperature": temperature,
       "rainfall": rainfall, "supply": supply, "distance_km": distance,
       "transport_cost": transport_cost, "storage_days": storage_days}

# Compute on demand, but also provide a default scenario so the dashboard is informative on first load.
if run or "analysis_result" not in st.session_state:
    try:
        demand, spoilage = predict(demand_model, spoilage_model, row)
        result = calculate_recommendations(demand, spoilage, supply, distance, transport_cost, safety_pct)
        st.session_state["analysis_result"] = {"row": row, "demand": demand, "spoilage": spoilage,
                                                "supply": supply, "distance": distance, "cost": transport_cost,
                                                "safety": safety_pct}
    except (ValueError, KeyError) as exc:
        st.error(f"Unable to analyse these inputs: {exc}")
        st.stop()
state = st.session_state["analysis_result"]
# Recompute consistently from saved inputs, so a rerun keeps the displayed scenario stable.
result = calculate_recommendations(state["demand"], state["spoilage"], state["supply"], state["distance"], state["cost"], state["safety"])

overview, prediction, insights, performance = st.tabs(["Overview & recommendations", "Prediction details", "Dataset insights", "Model performance"])
with overview:
    st.subheader("Scenario summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted demand", f"{result.predicted_demand:.1f} units")
    c2.metric("Predicted spoilage", f"{result.spoilage_rate * 100:.1f}%")
    c3.metric("Target stock", f"{result.target_stock:.1f} units")
    c4, c5, c6 = st.columns(3)
    c4.metric("Expected wastage", f"{result.expected_wastage:.1f} units")
    c5.metric("Expected usable supply", f"{result.expected_usable_supply:.1f} units")
    c6.metric("Estimated shortage", f"{result.shortage:.1f} units")
    st.subheader("Recommendations")
    st.info(f"**Inventory / procurement — {result.inventory_action}.** {result.inventory_reason} Suggested procurement: {result.procurement_quantity:.1f} units.")
    st.warning(f"**Storage — {result.storage_action}.** {result.storage_reason}")
    st.success(f"**Transport — {result.transport_action}.** {result.transport_reason}")
    st.caption("Recommendations are based on illustrative thresholds, not industry standards or a mathematical optimizer.")
    st.subheader("Decision summary")
    summary = pd.DataFrame([
        ("Predicted demand", f"{result.predicted_demand:.1f} units"),
        ("Gross available supply", f"{result.gross_supply:.1f} units"),
        ("Expected wastage", f"{result.expected_wastage:.1f} units"),
        ("Expected usable supply", f"{result.expected_usable_supply:.1f} units"),
        ("Target stock", f"{result.target_stock:.1f} units"),
        ("Estimated shortage", f"{result.shortage:.1f} units"),
        ("Estimated surplus", f"{result.surplus:.1f} units"),
        ("Transport cost input", f"{result.transport_cost_input:.2f} assumed currency units"),
    ], columns=["Metric", "Value"])
    st.dataframe(summary, hide_index=True, use_container_width=True)
with prediction:
    st.subheader("Inputs used for the current scenario")
    st.dataframe(pd.DataFrame([state["row"]]), hide_index=True, use_container_width=True)
    st.markdown("**Pipeline:** user inputs → feature preprocessing → separate demand and spoilage regressors → rule-based calculations.")
    st.markdown("**Formulas:** target stock = predicted demand × (1 + safety buffer); expected wastage = supply × spoilage rate; usable supply = supply − wastage; shortage/surplus are measured against target stock.")
    st.caption("The prediction is a model estimate. It is not measured demand or observed spoilage.")
with insights:
    st.subheader("Dataset overview")
    a, b, c = st.columns(3)
    a.metric("Records", f"{len(data)}")
    b.metric("Crop types", f"{data.crop.nunique()}")
    c.metric("Regions", f"{data.region.nunique()}")
    st.markdown("**Average demand by crop**")
    st.bar_chart(data.groupby("crop", as_index=True)["demand"].mean())
    st.markdown("**Average demand by region**")
    st.bar_chart(data.groupby("region", as_index=True)["demand"].mean())
    st.markdown("**Average spoilage rate by crop (%)**")
    st.bar_chart((data.groupby("crop")["spoilage_rate"].mean() * 100).rename("Average spoilage (%)"))
    st.markdown("**Storage duration versus spoilage rate**")
    st.scatter_chart(data, x="storage_days", y="spoilage_rate", color="crop")
    st.markdown("**Transport distance versus cost**")
    st.scatter_chart(data, x="distance_km", y="transport_cost", color="region")
    st.caption("These are descriptive patterns in generated data; correlation does not establish causation.")
with performance:
    report_path = ROOT / "reports" / "model_evaluation.json"
    comparison_path = ROOT / "reports" / "model_comparison.csv"
    if comparison_path.exists():
        comp = pd.read_csv(comparison_path)
        st.dataframe(comp, hide_index=True, use_container_width=True)
        st.markdown("**Test MAE by algorithm and target**")
        st.bar_chart(comp.pivot(index="algorithm", columns="target", values="test_mae"))
    else:
        st.info("Model comparison not found. Run `python train_model.py`.")
    if report_path.exists():
        report = json.loads(report_path.read_text())
        st.json(report)
    for target in ("demand", "spoilage_rate"):
        fig = ROOT / "reports" / "figures" / f"{target}_actual_vs_predicted.png"
        if fig.exists():
            st.image(str(fig), caption=f"Held-out test set: {target.replace('_', ' ').title()}", use_container_width=True)
    st.caption("Metrics are measured on a held-out split of synthetic data. They do not validate performance in real agricultural operations.")

with st.expander("Data validation and limitations"):
    st.write(f"Validated dataset: {len(data)} records × {len(data.columns)} columns.")
    st.write("Missing values:", int(data.isna().sum().sum()))
    st.write("Exact duplicate rows:", int(data.duplicated().sum()))
    st.write("Crop types:", ", ".join(sorted(data.crop.unique())))
    st.write("Regions:", ", ".join(sorted(data.region.unique())))
    st.write("Limitations: synthetic dataset, one fixed train/test split, no live APIs or sensors, and rule-based logistics suggestions rather than route/cost optimisation.")
st.divider()
st.caption("Educational decision-support prototype · thresholds are illustrative and are not validated operational standards.")
