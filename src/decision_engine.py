from dataclasses import dataclass
import math

@dataclass(frozen=True)
class RecommendationResult:
    predicted_demand: float
    spoilage_rate: float
    gross_supply: float
    target_stock: float
    expected_wastage: float
    expected_usable_supply: float
    shortage: float
    surplus: float
    procurement_quantity: float
    transport_cost_input: float
    inventory_action: str
    inventory_reason: str
    storage_action: str
    storage_reason: str
    transport_action: str
    transport_reason: str


def calculate_recommendations(predicted_demand, spoilage_rate, supply, distance, transport_cost, safety_pct=10):
    values = [predicted_demand, spoilage_rate, supply, distance, transport_cost, safety_pct]
    if any(not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in values):
        raise ValueError("All inputs must be finite numeric values.")
    if predicted_demand < 0 or supply < 0 or distance < 0 or transport_cost < 0:
        raise ValueError("Demand, supply, distance, and transport cost cannot be negative.")
    if not 0 <= spoilage_rate <= 1:
        raise ValueError("Spoilage rate must be between 0 and 1.")
    if not 0 <= safety_pct <= 100:
        raise ValueError("Safety-stock buffer must be between 0 and 100%.")
    target = predicted_demand * (1 + safety_pct / 100)
    wastage = supply * spoilage_rate
    usable = max(0.0, supply - wastage)
    shortage = max(0.0, target - usable)
    surplus = max(0.0, usable - target)
    ratio = usable / target if target > 0 else (float("inf") if usable > 0 else 1.0)
    if ratio < 0.85:
        inv_action, inv_reason = "Increase procurement", "Usable supply is below 85% of target stock."
    elif ratio > 1.25:
        inv_action, inv_reason = "Review surplus / redirect stock", "Usable supply is above 125% of target stock."
    else:
        inv_action, inv_reason = "Maintain / monitor inventory", "Usable supply is within the illustrative target band."
    if spoilage_rate > 0.20:
        store_action, store_reason = "Prioritise rapid dispatch and suitable cold storage", "Predicted spoilage risk is above 20%."
    elif spoilage_rate >= 0.10:
        store_action, store_reason = "Monitor storage conditions and duration", "Predicted spoilage risk is between 10% and 20%."
    else:
        store_action, store_reason = "Continue routine monitoring", "Predicted spoilage risk is below 10%."
    if distance > 300:
        transport_action, transport_reason = "Review consolidation or nearer distribution options", "Distance exceeds the illustrative 300 km threshold."
    else:
        transport_action, transport_reason = "Review the entered transport cost", "Distance is at or below the illustrative 300 km threshold; no route optimisation is performed."
    return RecommendationResult(float(predicted_demand), float(spoilage_rate), float(supply), float(target),
        float(wastage), float(usable), float(shortage), float(surplus), float(shortage), float(transport_cost),
        inv_action, inv_reason, store_action, store_reason, transport_action, transport_reason)
