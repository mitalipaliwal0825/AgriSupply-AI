from pathlib import Path
import sys
import pandas as pd
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_validation import load_and_validate
from src.decision_engine import calculate_recommendations
from src.model_utils import load_models, predict


def test_dataset_loads_and_schema_validates():
    df = load_and_validate(ROOT / "data" / "agriculture_supply_chain.csv")
    assert df.shape == (300, 12)
    assert not df.isna().any().any()


def test_missing_column_rejected(tmp_path):
    df = pd.read_csv(ROOT / "data" / "agriculture_supply_chain.csv").drop(columns=["crop"])
    p = tmp_path / "bad.csv"; df.to_csv(p, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_and_validate(p)


def test_invalid_spoilage_rejected(tmp_path):
    df = pd.read_csv(ROOT / "data" / "agriculture_supply_chain.csv"); df.loc[0, "spoilage_rate"] = 1.5
    p = tmp_path / "bad.csv"; df.to_csv(p, index=False)
    with pytest.raises(ValueError, match="between 0 and 1"):
        load_and_validate(p)


def test_decision_arithmetic():
    r = calculate_recommendations(100, .1, 80, 100, 200, 10)
    assert r.target_stock == pytest.approx(110)
    assert r.expected_wastage == pytest.approx(8)
    assert r.expected_usable_supply == pytest.approx(72)
    assert r.shortage == pytest.approx(38)
    assert r.procurement_quantity == pytest.approx(38)


@pytest.mark.parametrize("args", [(-1, .1, 5, 1, 1, 10), (1, 1.1, 5, 1, 1, 10), (1, .1, -5, 1, 1, 10), (1, .1, 5, 1, 1, 101)])
def test_invalid_decision_inputs(args):
    with pytest.raises(ValueError):
        calculate_recommendations(*args)


def test_zero_supply_and_zero_target():
    r = calculate_recommendations(0, 0, 0, 0, 0, 0)
    assert r.shortage == 0 and r.surplus == 0


def test_model_load_and_predictions():
    demand_model, spoilage_model = load_models(ROOT / "models")
    row = {"crop":"Tomato", "region":"North", "month":6, "temperature":28.0, "rainfall":80.0,
           "supply":130.0, "distance_km":120.0, "transport_cost":300.0, "storage_days":5}
    demand, spoilage = predict(demand_model, spoilage_model, row)
    assert demand >= 0
    assert 0 <= spoilage <= 1
    assert predict(demand_model, spoilage_model, row) == pytest.approx((demand, spoilage))


def test_unseen_categories_supported():
    demand_model, spoilage_model = load_models(ROOT / "models")
    row = {"crop":"NewCrop", "region":"Central", "month":6, "temperature":25.0, "rainfall":50.0,
           "supply":100.0, "distance_km":50.0, "transport_cost":100.0, "storage_days":2}
    demand, spoilage = predict(demand_model, spoilage_model, row)
    assert demand >= 0 and 0 <= spoilage <= 1


def test_missing_models_raise_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Run `python train_model.py`"):
        load_models(tmp_path)
