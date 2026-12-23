"""Shared feature schema, sensor definitions, TOU tariff bands, and Pydantic models."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

ROOM_SENSORS: List[Dict[str, str]] = [
    {"id": "T1", "rh_id": "RH_1", "name": "Kitchen", "zone": "Active"},
    {"id": "T2", "rh_id": "RH_2", "name": "Living Room", "zone": "Active"},
    {"id": "T3", "rh_id": "RH_3", "name": "Laundry Room", "zone": "Utility"},
    {"id": "T4", "rh_id": "RH_4", "name": "Office", "zone": "Work"},
    {"id": "T5", "rh_id": "RH_5", "name": "Bathroom", "zone": "Utility"},
    {"id": "T6", "rh_id": "RH_6", "name": "North Outside", "zone": "Exterior"},
    {"id": "T7", "rh_id": "RH_7", "name": "Ironing Room", "zone": "Utility"},
    {"id": "T8", "rh_id": "RH_8", "name": "Teenager Room", "zone": "Sleeping"},
    {"id": "T9", "rh_id": "RH_9", "name": "Parents Room", "zone": "Sleeping"},
]

FORECAST_FEATURES: List[str] = [
    "hour_sin", "hour_cos", "nsm_sin", "nsm_cos", "dow_sin", "dow_cos", "is_weekend",
    "lights_wh", "t_indoor_c", "rh_indoor_pct", "t_outdoor_c", "rh_outdoor_pct",
    "t_diff_in_out", "rh_diff_in_out", "windspeed_ms", "pressure_mm_hg", "visibility_km", "t_dewpoint_c",
    "lag_1_wh", "lag_2_wh", "lag_3_wh", "lag_6_wh", "lag_144_wh", "lag_diff_1_2",
    "rolling_mean_6_wh", "rolling_med_6_wh", "rolling_max_6_wh", "rolling_std_6_wh",
    "rolling_mean_18_wh", "lag_delta_1_mean6",
]

ANOMALY_FEATURES: List[str] = [
    "hour_sin", "hour_cos", "is_weekend", "log_appliances_wh",
    "residual_wh", "abs_residual_wh", "rolling_mean_6_wh", "ratio_to_baseline",
]

CLUSTER_FEATURES: List[str] = [
    "hour_sin", "hour_cos", "log_appliances_wh", "log_lights_wh",
]

DEFAULT_CLUSTER_LABELS: Dict[int, Dict[str, str]] = {
    0: {"name": "Quiet Base Load", "description": "Steady low standby draw.", "color": "#6f7c75"},
    1: {"name": "Active Evening", "description": "Lights and daily household load.", "color": "#c27a1a"},
    2: {"name": "High Surge", "description": "Heavy appliances running.", "color": "#b83236"},
    3: {"name": "Daytime Moderate", "description": "Regular daytime use.", "color": "#2d936c"},
    4: {"name": "Late Night Standby", "description": "Minimal overnight draw.", "color": "#94a099"},
    5: {"name": "Morning Ramp", "description": "Wake-up appliance ramp.", "color": "#0d7a52"},
}


def get_tou_band(hour: int) -> Dict[str, Any]:
    """Illustrative Time-of-Use (TOU) tariff band for an hour (0..23)."""
    h = int(hour) % 24
    if 0 <= h <= 5:
        return {"band": "off_peak", "label": "Night (12–6 AM)", "mult": 0.75}
    if 17 <= h <= 20:
        return {"band": "peak", "label": "Peak (5–9 PM)", "mult": 1.45}
    return {"band": "standard", "label": "Daytime (rest)", "mult": 1.0}


def compute_engineered_row(raw: Dict[str, Any]) -> Dict[str, float]:
    """Compute leak-free derived features for a single prediction request."""
    hour = int(raw.get("hour", 12))
    minute = int(raw.get("minute", 0))
    day_of_week = int(raw.get("day_of_week", 2))
    nsm = hour * 60.0 + minute
    is_weekend = 1.0 if day_of_week >= 5 else 0.0

    lights_wh = float(raw.get("lights_wh", 0.0))
    t_indoor_c = float(raw.get("t_indoor_c", 21.5))
    rh_indoor_pct = float(raw.get("rh_indoor_pct", 40.5))
    t_outdoor_c = float(raw.get("t_outdoor_c", 8.0))
    rh_outdoor_pct = float(raw.get("rh_outdoor_pct", 78.0))
    windspeed_ms = float(raw.get("windspeed_ms", 4.0))
    pressure_mm_hg = float(raw.get("pressure_mm_hg", 755.5))
    visibility_km = float(raw.get("visibility_km", 40.0))
    t_dewpoint_c = float(raw.get("t_dewpoint_c", 4.0))

    lag_1_wh = float(raw.get("lag_1_wh", 65.0))
    rolling_mean_6_wh = float(raw.get("rolling_mean_6_wh", lag_1_wh))
    rolling_std_6_wh = float(raw.get("rolling_std_6_wh", 18.0))
    lag_2_wh = float(raw.get("lag_2_wh", lag_1_wh))
    lag_3_wh = float(raw.get("lag_3_wh", rolling_mean_6_wh))
    lag_6_wh = float(raw.get("lag_6_wh", rolling_mean_6_wh))
    lag_144_wh = float(raw.get("lag_144_wh", rolling_mean_6_wh))
    rolling_med_6_wh = float(raw.get("rolling_med_6_wh", rolling_mean_6_wh))
    rolling_max_6_wh = float(raw.get("rolling_max_6_wh", max(lag_1_wh, rolling_mean_6_wh)))
    rolling_mean_18_wh = float(raw.get("rolling_mean_18_wh", rolling_mean_6_wh))

    return {
        "hour": float(hour),
        "minute": float(minute),
        "day_of_week": float(day_of_week),
        "is_weekend": is_weekend,
        "hour_sin": math.sin(2.0 * math.pi * hour / 24.0),
        "hour_cos": math.cos(2.0 * math.pi * hour / 24.0),
        "nsm_sin": math.sin(2.0 * math.pi * nsm / 1440.0),
        "nsm_cos": math.cos(2.0 * math.pi * nsm / 1440.0),
        "dow_sin": math.sin(2.0 * math.pi * day_of_week / 7.0),
        "dow_cos": math.cos(2.0 * math.pi * day_of_week / 7.0),
        "lights_wh": lights_wh,
        "log_lights_wh": math.log1p(max(0.0, lights_wh)),
        "t_indoor_c": t_indoor_c,
        "rh_indoor_pct": rh_indoor_pct,
        "t_outdoor_c": t_outdoor_c,
        "rh_outdoor_pct": rh_outdoor_pct,
        "t_diff_in_out": t_indoor_c - t_outdoor_c,
        "rh_diff_in_out": rh_indoor_pct - rh_outdoor_pct,
        "windspeed_ms": windspeed_ms,
        "pressure_mm_hg": pressure_mm_hg,
        "visibility_km": visibility_km,
        "t_dewpoint_c": t_dewpoint_c,
        "lag_1_wh": lag_1_wh,
        "lag_2_wh": lag_2_wh,
        "lag_3_wh": lag_3_wh,
        "lag_6_wh": lag_6_wh,
        "lag_144_wh": lag_144_wh,
        "lag_diff_1_2": lag_1_wh - lag_2_wh,
        "rolling_mean_6_wh": rolling_mean_6_wh,
        "rolling_med_6_wh": rolling_med_6_wh,
        "rolling_max_6_wh": rolling_max_6_wh,
        "rolling_std_6_wh": rolling_std_6_wh,
        "rolling_mean_18_wh": rolling_mean_18_wh,
        "lag_delta_1_mean6": lag_1_wh - rolling_mean_6_wh,
    }


class EnergyInput(BaseModel):
    hour: int = Field(default=12, ge=0, le=23)
    minute: int = Field(default=0, ge=0, le=59)
    day_of_week: int = Field(default=2, ge=0, le=6)
    lights_wh: float = Field(default=0.0, ge=0.0, le=200.0)
    t_indoor_c: float = Field(default=21.5, ge=-10.0, le=55.0)
    rh_indoor_pct: float = Field(default=40.5, ge=0.0, le=100.0)
    t_outdoor_c: float = Field(default=8.0, ge=-30.0, le=55.0)
    rh_outdoor_pct: float = Field(default=78.0, ge=0.0, le=100.0)
    windspeed_ms: float = Field(default=4.0, ge=0.0, le=40.0)
    pressure_mm_hg: float = Field(default=755.5, ge=650.0, le=820.0)
    visibility_km: float = Field(default=40.0, ge=0.0, le=100.0)
    t_dewpoint_c: float = Field(default=4.0, ge=-35.0, le=40.0)
    lag_1_wh: float = Field(default=65.0, ge=0.0, le=2000.0)
    lag_2_wh: Optional[float] = Field(default=None, ge=0.0, le=2000.0)
    lag_3_wh: Optional[float] = Field(default=None, ge=0.0, le=2000.0)
    lag_6_wh: Optional[float] = Field(default=None, ge=0.0, le=2000.0)
    lag_144_wh: Optional[float] = Field(default=None, ge=0.0, le=2000.0)
    rolling_mean_6_wh: float = Field(default=65.0, ge=0.0, le=2000.0)
    rolling_med_6_wh: Optional[float] = Field(default=None, ge=0.0, le=2000.0)
    rolling_max_6_wh: Optional[float] = Field(default=None, ge=0.0, le=2000.0)
    rolling_std_6_wh: float = Field(default=18.0, ge=0.0, le=1000.0)
    rolling_mean_18_wh: Optional[float] = Field(default=None, ge=0.0, le=2000.0)
    actual_appliances_wh: Optional[float] = Field(default=None, ge=0.0, le=2500.0)


class PredictionResponse(BaseModel):
    predicted_wh: float
    predicted_lower_wh: float
    predicted_upper_wh: float
    effective_wh: float
    residual_wh: Optional[float]
    is_anomaly: bool
    anomaly_type: str
    anomaly_score: float
    anomaly_reason: str
    cluster_id: int
    cluster_name: str
    cluster_description: str
    cluster_color: str
    tou_band: str
    tou_label: str
    tou_mult: float
    insight: str
    recommended_action: str


class WhatIfRequest(BaseModel):
    hour: int = Field(default=19, ge=0, le=23)
    reduction_pct: float = Field(default=15.0, ge=0.0, le=80.0)
    tariff_per_kwh: float = Field(default=8.0, ge=0.0, le=100.0)
    use_tou_tariff: bool = Field(default=True)
    shift_from_peak: bool = Field(default=False)
