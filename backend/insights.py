"""Plain-English energy guidance, cost/CO2 calculations, and honest disclosures."""

from __future__ import annotations

from typing import Any, Dict, Optional

GRID_EMISSION_FACTOR_KG_PER_KWH = 0.71  # Illustrative average grid factor (CEA India approx.)

DISCLAIMER_TEXT = (
    "Data: UCI Appliances Energy Prediction (ID 374, CC BY 4.0) — one Belgian low-energy home logged Jan–May 2016. "
    "Decision-support screening only: flagged spikes do not prove faults or waste, and CO₂ uses an illustrative "
    "0.71 kg/kWh factor."
)


def estimate_cost_and_co2(kwh: float, tariff_per_kwh: float, rate_mult: float = 1.0) -> Dict[str, float]:
    safe_kwh = max(0.0, float(kwh))
    cost = safe_kwh * max(0.0, float(tariff_per_kwh)) * max(0.0, float(rate_mult))
    co2_kg = safe_kwh * GRID_EMISSION_FACTOR_KG_PER_KWH
    return {"cost": round(cost, 2), "co2_kg": round(co2_kg, 2)}


def co2_equivalents(co2_kg: float) -> Dict[str, float]:
    kg = max(0.0, float(co2_kg))
    return {
        "km_driven": round(kg / 0.192, 1),          # ~192 g CO2/km avg petrol car
        "phone_charges": round(kg / 0.0082, 0),     # ~8.2 g CO2/full charge
        "led_hours": round(kg / (0.010 * GRID_EMISSION_FACTOR_KG_PER_KWH), 0),  # 10 W LED
    }


def build_insight(
    predicted_wh: float,
    actual_wh: Optional[float],
    is_anomaly: bool,
    anomaly_type: str,
    cluster_name: str,
    tou_band: str,
    hour: int,
) -> Dict[str, str]:
    ref_wh = actual_wh if actual_wh is not None else predicted_wh
    delta = (actual_wh - predicted_wh) if actual_wh is not None else 0.0

    if is_anomaly and anomaly_type == "high_spike":
        msg = (
            f"Spike flagged: {ref_wh:.0f} Wh vs {predicted_wh:.0f} Wh expected "
            f"(+{delta:.0f} Wh) during {cluster_name}."
            if actual_wh is not None
            else f"Forecast sits well above recent hour ({ref_wh:.0f} Wh) during {cluster_name}."
        )
        act = (
            "Peak rate window (5–9 PM): stagger laundry, dishwasher, or water heater past 10 PM."
            if tou_band == "peak"
            else "Check high-wattage appliances (heater, kettle, dryer) running together."
        )
    elif is_anomaly and anomaly_type == "low_drop":
        msg = (
            f"Sudden drop: {ref_wh:.0f} Wh vs {predicted_wh:.0f} Wh expected ({delta:.0f} Wh)."
            if actual_wh is not None
            else f"Unusually low load ({ref_wh:.0f} Wh) relative to recent baseline."
        )
        act = "Verify whether an appliance finished early, a breaker tripped, or a reading dipped."
    elif is_anomaly:
        msg = f"Unusual time/load pattern ({ref_wh:.0f} Wh at {hour:02d}:00) compared to similar intervals."
        act = "Spot-check lighting and standby devices left running off-schedule."
    elif tou_band == "peak" and ref_wh >= 120:
        msg = f"Normal evening demand ({ref_wh:.0f} Wh), but billed at peak rate (1.45×)."
        act = "Pre-heat or delay flexible cycles to night hours (12–6 AM, 0.75× rate)."
    else:
        msg = f"Within normal range ({ref_wh:.0f} Wh) for {cluster_name.lower()} at {hour:02d}:00."
        act = "No action needed — steady pattern."

    return {"insight": msg, "recommended_action": act}
