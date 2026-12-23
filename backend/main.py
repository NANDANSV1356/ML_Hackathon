"""Project EcoEnergy — FastAPI Backend serving real UCI 374 data and 3 pickle (.pkl) models."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel, Field

from assistant import run_agent
from insights import (
    DISCLAIMER_TEXT,
    GRID_EMISSION_FACTOR_KG_PER_KWH,
    build_insight,
    co2_equivalents,
    estimate_cost_and_co2,
)
from predictors import EcoModelHub
from schema import (
    ANOMALY_FEATURES,
    CLUSTER_FEATURES,
    FORECAST_FEATURES,
    ROOM_SENSORS,
    EnergyInput,
    PredictionResponse,
    WhatIfRequest,
    get_tou_band,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_CSV = DATA_DIR / "processed_energy_data.csv"
DEMO_CSV = DATA_DIR / "demo_unseen_samples.csv"
METRICS_JSON = DATA_DIR / "model_metrics.json"
EDA_JSON = DATA_DIR / "eda_summary.json"

app = FastAPI(
    title="Project EcoEnergy API",
    description="Smart Energy Consumption & Conservation — Real UCI 374 + pickle (.pkl) models",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

hub = EcoModelHub()
_DF_CACHE: Dict[str, Any] = {"mtime": 0.0, "df": None, "model_gen": 0, "scored": {}}


def _get_processed_df() -> pd.DataFrame:
    if not PROCESSED_CSV.exists():
        raise HTTPException(
            status_code=404,
            detail="processed_energy_data.csv not found. Run notebooks/00_data_prep_and_eda.ipynb first.",
        )
    mtime = PROCESSED_CSV.stat().st_mtime
    if _DF_CACHE["df"] is None or _DF_CACHE["mtime"] != mtime:
        _DF_CACHE["df"] = pd.read_csv(PROCESSED_CSV)
        _DF_CACHE["mtime"] = mtime
        _DF_CACHE["scored"] = {}
    return _DF_CACHE["df"]


def _get_scored_windows(days: int) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    df = _get_processed_df()
    key = (_DF_CACHE["mtime"], _DF_CACHE["model_gen"], days)
    if key in _DF_CACHE["scored"]:
        return _DF_CACHE["scored"][key]
    window_rows = min(len(df), days * 144)
    cur_raw = df.tail(window_rows).reset_index(drop=True)
    prev_start = max(0, len(df) - 2 * window_rows)
    prev_raw = df.iloc[prev_start : len(df) - window_rows].reset_index(drop=True)
    scored = hub.score_dataframe_vectorized(cur_raw)
    prev_scored = hub.score_dataframe_vectorized(prev_raw) if len(prev_raw) >= 144 else None
    _DF_CACHE["scored"][key] = (scored, prev_scored)
    return scored, prev_scored


def _load_json(path: Path, default: Dict[str, Any]) -> Dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return default


def _aggregate_series(scored: pd.DataFrame, bucket_size: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    n = len(scored)
    for start in range(0, n, bucket_size):
        chunk = scored.iloc[start : start + bucket_size]
        any_anom = bool(chunk["is_anomaly"].any())
        rep = chunk.loc[chunk["anomaly_score"].idxmax()] if any_anom else chunk.iloc[0]
        actual_sum = float(chunk["appliances_wh"].sum())
        pred_sum = float(chunk["predicted_wh"].sum())
        low_sum = float(chunk["predicted_lower_wh"].sum())
        high_sum = float(chunk["predicted_upper_wh"].sum())
        lights_sum = float(chunk["lights_wh"].sum())
        hour = int(chunk["hour"].iloc[0])
        tou = get_tou_band(hour)
        rows.append(
            {
                "label": str(chunk["timestamp"].iloc[0])[5:16],
                "timestamp": str(rep["timestamp"]),
                "actual_wh": round(actual_sum / len(chunk), 1),
                "predicted_wh": round(pred_sum / len(chunk), 1),
                "predicted_lower_wh": round(low_sum / len(chunk), 1),
                "predicted_upper_wh": round(high_sum / len(chunk), 1),
                "band_base": round(low_sum / len(chunk), 1),
                "band_range": round(max(0.0, (high_sum - low_sum) / len(chunk)), 1),
                "lights_wh": round(lights_sum / len(chunk), 1),
                "is_anomaly": any_anom,
                "anomaly_type": str(rep["anomaly_type"]),
                "anomaly_score": round(float(rep["anomaly_score"]), 3),
                "cluster_id": int(rep["cluster_id"]),
                "cluster_name": str(rep["cluster_name"]),
                "tou_band": tou["band"],
                "hour": int(rep["hour"]),
                "day_of_week": int(rep["day_of_week"]),
                "lag_1_wh": round(float(rep["lag_1_wh"]), 1),
                "rolling_mean_6_wh": round(float(rep["rolling_mean_6_wh"]), 1),
                "rolling_std_6_wh": round(float(rep["rolling_std_6_wh"]), 1),
                "t_indoor_c": round(float(rep["t_indoor_c"]), 2),
                "rh_indoor_pct": round(float(rep["rh_indoor_pct"]), 1),
                "t_outdoor_c": round(float(rep["t_outdoor_c"]), 2),
                "rh_outdoor_pct": round(float(rep["rh_outdoor_pct"]), 1),
                "windspeed_ms": round(float(rep["windspeed_ms"]), 1),
                "pressure_mm_hg": round(float(rep["pressure_mm_hg"]), 1),
            }
        )
    return rows


def _window_cost(scored: pd.DataFrame, tariff: float, use_tou: bool) -> float:
    kwh_ser = scored["appliances_wh"] / 1000.0
    if not use_tou:
        return float(kwh_ser.sum() * tariff)
    mults = scored["hour"].apply(lambda h: get_tou_band(int(h))["mult"])
    return float((kwh_ser * mults * tariff).sum())


def _build_presets(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    tail = df.tail(3919)  # Unseen May 2016 test split
    def _pick(cond: pd.Series, fallback_idx: int) -> Dict[str, Any]:
        sub = tail[cond]
        row = sub.iloc[0] if len(sub) > 0 else tail.iloc[fallback_idx]
        return {
            "hour": int(row["hour"]),
            "minute": int(row["minute"]),
            "day_of_week": int(row["day_of_week"]),
            "lights_wh": round(float(row["lights_wh"]), 1),
            "t_indoor_c": round(float(row["t_indoor_c"]), 2),
            "rh_indoor_pct": round(float(row["rh_indoor_pct"]), 1),
            "t_outdoor_c": round(float(row["t_outdoor_c"]), 2),
            "rh_outdoor_pct": round(float(row["rh_outdoor_pct"]), 1),
            "windspeed_ms": round(float(row["windspeed_ms"]), 1),
            "pressure_mm_hg": round(float(row["pressure_mm_hg"]), 1),
            "visibility_km": round(float(row["visibility_km"]), 1),
            "t_dewpoint_c": round(float(row["t_dewpoint_c"]), 2),
            "lag_1_wh": round(float(row["lag_1_wh"]), 1),
            "lag_2_wh": round(float(row["lag_2_wh"]), 1),
            "lag_3_wh": round(float(row["lag_3_wh"]), 1),
            "lag_6_wh": round(float(row["lag_6_wh"]), 1),
            "lag_144_wh": round(float(row["lag_144_wh"]), 1),
            "rolling_mean_6_wh": round(float(row["rolling_mean_6_wh"]), 1),
            "rolling_med_6_wh": round(float(row["rolling_med_6_wh"]), 1),
            "rolling_max_6_wh": round(float(row["rolling_max_6_wh"]), 1),
            "rolling_std_6_wh": round(float(row["rolling_std_6_wh"]), 1),
            "rolling_mean_18_wh": round(float(row["rolling_mean_18_wh"]), 1),
            "actual_appliances_wh": round(float(row["appliances_wh"]), 1),
            "timestamp": str(row["timestamp"]),
        }

    return {
        "night_quiet": _pick((tail["hour"].between(2, 4)) & (tail["appliances_wh"].between(40, 60)), 10),
        "day_normal": _pick((tail["hour"].between(11, 14)) & (tail["appliances_wh"].between(70, 110)), 200),
        "evening_peak": _pick((tail["hour"].between(18, 20)) & ((tail["appliances_wh"] - tail["rolling_mean_6_wh"]) >= 300), -1),
        "low_drop": _pick((tail["rolling_mean_6_wh"] >= 220) & (tail["appliances_wh"] <= 120), 50),
    }


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_sources": hub.status(),
        "records_available": PROCESSED_CSV.exists(),
    }


@app.post("/api/models/reload")
def reload_models() -> Dict[str, Any]:
    sources = hub.reload()
    _DF_CACHE["model_gen"] += 1
    _DF_CACHE["scored"] = {}
    return {"status": "reloaded", "model_sources": sources}


@app.get("/api/eda")
def get_eda() -> Dict[str, Any]:
    return _load_json(EDA_JSON, {"quality": {"missing_values": 0}, "error": "Run 00_data_prep_and_eda.ipynb"})


@app.get("/api/day-replay")
def get_day_replay(
    date: str = Query(default="", description="Optional YYYY-MM-DD date from the real UCI log"),
    tariff_per_kwh: float = Query(default=8.0, ge=0.0, le=100.0),
    use_tou_tariff: bool = Query(default=True),
) -> Dict[str, Any]:
    """Return real 10-minute UCI 374 intervals scored by all 3 .pkl models for one calendar day.

    Power (kW) = Wh per 10-min interval * 6 / 1000. Kept strictly separate from energy (kWh).
    """
    scored, _ = _get_scored_windows(14)
    scored = scored.copy()
    scored["_day"] = scored["timestamp"].astype(str).str.slice(0, 10)
    available_days = sorted(scored["_day"].unique().tolist())
    # Keep only complete or near-complete days for clean 24h playback
    day_counts = scored.groupby("_day").size().to_dict()
    good_days = [d for d in available_days if day_counts.get(d, 0) >= 72] or available_days
    chosen = date if date in good_days else good_days[-1]
    sub = scored[scored["_day"] == chosen].reset_index(drop=True)

    rows: List[Dict[str, Any]] = []
    for _, r in sub.iterrows():
        ts = str(r["timestamp"])
        h = int(r["hour"])
        m = int(r["minute"])
        app_wh = float(r["appliances_wh"])
        lights_wh = float(r["lights_wh"])
        pred_wh = float(r["predicted_wh"])
        low_wh = float(r["predicted_lower_wh"])
        high_wh = float(r["predicted_upper_wh"])
        tou = get_tou_band(h)
        rows.append(
            {
                "timestamp": ts,
                "m": h * 60 + m,
                "label": f"{h:02d}:{m:02d}",
                "hour": h,
                "minute": m,
                "day_of_week": int(r["day_of_week"]),
                "actual_wh": round(app_wh, 1),
                "lights_wh": round(lights_wh, 1),
                "predicted_wh": round(pred_wh, 1),
                "lower_wh": round(low_wh, 1),
                "upper_wh": round(high_wh, 1),
                "residual_wh": round(float(r["residual_wh"]), 1) if pd.notna(r["residual_wh"]) else 0.0,
                "actual_kw": round(app_wh * 6.0 / 1000.0, 3),
                "lights_kw": round(lights_wh * 6.0 / 1000.0, 3),
                "total_kw": round((app_wh + lights_wh) * 6.0 / 1000.0, 3),
                "pred_kw": round(pred_wh * 6.0 / 1000.0, 3),
                "low_kw": round(low_wh * 6.0 / 1000.0, 3),
                "high_kw": round(high_wh * 6.0 / 1000.0, 3),
                "t_indoor_c": round(float(r["t_indoor_c"]), 1),
                "t_outdoor_c": round(float(r["t_outdoor_c"]), 1),
                "rh_indoor_pct": round(float(r["rh_indoor_pct"]), 1),
                "rh_outdoor_pct": round(float(r["rh_outdoor_pct"]), 1),
                "windspeed_ms": round(float(r["windspeed_ms"]), 1),
                "pressure_mm_hg": round(float(r["pressure_mm_hg"]), 1),
                "lag_1_wh": round(float(r["lag_1_wh"]), 1),
                "rolling_mean_6_wh": round(float(r["rolling_mean_6_wh"]), 1),
                "rolling_std_6_wh": round(float(r["rolling_std_6_wh"]), 1),
                "is_anomaly": bool(r["is_anomaly"]),
                "anomaly_type": str(r["anomaly_type"]),
                "anomaly_score": round(float(r["anomaly_score"]), 3),
                "cluster_name": str(r["cluster_name"]),
                "cluster_color": str(r["cluster_color"]),
                "tou_band": tou["band"],
                "tou_label": tou["label"],
                "tou_mult": tou["mult"],
                "rooms": [
                    {
                        "id": rs["id"],
                        "name": rs["name"],
                        "zone": rs["zone"],
                        "temp_c": round(float(r[rs["id"]]), 1) if rs["id"] in sub.columns else round(float(r["t_indoor_c"]), 1),
                        "rh_pct": round(float(r[rs["rh_id"]]), 1) if rs["rh_id"] in sub.columns else round(float(r["rh_indoor_pct"]), 1),
                    }
                    for rs in ROOM_SENSORS
                ],
            }
        )

    app_kwh = float(sub["appliances_wh"].sum() / 1000.0)
    lights_kwh = float(sub["lights_wh"].sum() / 1000.0)
    pred_kwh = float(sub["predicted_wh"].sum() / 1000.0)
    day_cost = _window_cost(sub, tariff_per_kwh, use_tou_tariff)
    jump_count = int(sub["is_anomaly"].sum())

    return {
        "date": chosen,
        "available_days": good_days[-8:],
        "intervals_count": len(rows),
        "summary": {
            "appliances_kwh": round(app_kwh, 2),
            "lights_kwh": round(lights_kwh, 2),
            "total_kwh": round(app_kwh + lights_kwh, 2),
            "predicted_kwh": round(pred_kwh, 2),
            "estimated_cost": round(day_cost, 2),
            "co2_kg": round((app_kwh + lights_kwh) * GRID_EMISSION_FACTOR_KG_PER_KWH, 2),
            "anomaly_count": jump_count,
            "high_spike_count": int((sub["anomaly_type"] == "high_spike").sum()),
            "low_drop_count": int((sub["anomaly_type"] == "low_drop").sum()),
            "peak_kw": round(max((x["total_kw"] for x in rows), default=0.0), 2),
        },
        "rows": rows,
    }


@app.get("/api/overview")
def get_overview(
    tariff_per_kwh: float = Query(default=8.0, ge=0.0, le=100.0),
    days: int = Query(default=7, ge=1, le=120),
    use_tou_tariff: bool = Query(default=True),
) -> Dict[str, Any]:
    scored, prev_scored = _get_scored_windows(days)
    metrics = _load_json(METRICS_JSON, {})
    fc = metrics.get("forecast", {})

    total_kwh = float(scored["appliances_wh"].sum() / 1000.0)
    pred_kwh = float(scored["predicted_wh"].sum() / 1000.0)
    avg_interval_wh = float(scored["appliances_wh"].mean())
    avg_daily_kwh = total_kwh / max(1, days)

    flat_cost = total_kwh * tariff_per_kwh
    active_cost = _window_cost(scored, tariff_per_kwh, use_tou_tariff)
    tou_diff = active_cost - flat_cost
    tou_diff_pct = (tou_diff / flat_cost * 100.0) if flat_cost > 0 else 0.0
    co2_kg = total_kwh * GRID_EMISSION_FACTOR_KG_PER_KWH

    anom_mask = scored["is_anomaly"]
    anom_count = int(anom_mask.sum())
    anom_rate = float(anom_count / len(scored) * 100.0) if len(scored) else 0.0
    high_spikes = int((scored["anomaly_type"] == "high_spike").sum())
    low_drops = int((scored["anomaly_type"] == "low_drop").sum())

    hourly_avg = scored.groupby("hour")["appliances_wh"].mean()
    peak_hour = int(hourly_avg.idxmax())
    peak_wh = float(hourly_avg.max())

    # Period-over-period delta
    if prev_scored is not None and len(prev_scored) >= 144:
        prev_kwh = float(prev_scored["appliances_wh"].sum() / 1000.0)
        prev_cost = _window_cost(prev_scored, tariff_per_kwh, use_tou_tariff)
        prev_anom = int(prev_scored["is_anomaly"].sum())
        period_delta = {
            "available": True,
            "prev_total_kwh": round(prev_kwh, 2),
            "prev_cost": round(prev_cost, 2),
            "prev_anomaly_count": prev_anom,
            "kwh_pct": round((total_kwh - prev_kwh) / prev_kwh * 100.0, 1) if prev_kwh > 0 else 0.0,
            "cost_pct": round((active_cost - prev_cost) / prev_cost * 100.0, 1) if prev_cost > 0 else 0.0,
            "anomaly_diff": anom_count - prev_anom,
        }
    else:
        period_delta = {"available": False, "kwh_pct": 0.0, "cost_pct": 0.0, "anomaly_diff": 0}

    # TOU band breakdown
    band_defs = [
        ("off_peak", "Night", "12–6 AM", 0.75),
        ("standard", "Daytime", "6 AM–5 PM & 9–12", 1.0),
        ("peak", "Peak", "5–9 PM", 1.45),
    ]
    tou_breakdown: List[Dict[str, Any]] = []
    for key, label, hrs, mult in band_defs:
        sub = scored[scored["hour"].apply(lambda h: get_tou_band(int(h))["band"] == key)]
        b_kwh = float(sub["appliances_wh"].sum() / 1000.0)
        b_cost = b_kwh * tariff_per_kwh * (mult if use_tou_tariff else 1.0)
        tou_breakdown.append(
            {
                "band": key,
                "label": label,
                "hours": hrs,
                "rate_mult": mult if use_tou_tariff else 1.0,
                "kwh": round(b_kwh, 2),
                "cost": round(b_cost, 2),
                "share_pct": round(b_kwh / total_kwh * 100.0, 1) if total_kwh > 0 else 0.0,
            }
        )
    peak_share = next((b["share_pct"] for b in tou_breakdown if b["band"] == "peak"), 0.0)

    # 48-tick daily efficiency score bar
    raw_score = 100.0 - min(45.0, anom_rate * 4.5) - min(30.0, max(0.0, peak_share - 18.0) * 1.1)
    score_val = int(round(max(12.0, min(98.0, raw_score))))
    score_label = "Steady" if score_val >= 78 else ("Watch" if score_val >= 58 else "High load")
    n_ticks = 48
    chunk_len = max(1, len(scored) // n_ticks)
    ticks: List[Dict[str, Any]] = []
    for i in range(n_ticks):
        sl = scored.iloc[i * chunk_len : (i + 1) * chunk_len]
        if len(sl) == 0:
            break
        r_rate = float(sl["is_anomaly"].mean())
        r_avg = float(sl["appliances_wh"].mean())
        tone = "bad" if r_rate >= 0.08 or r_avg >= 180 else ("warn" if r_rate >= 0.03 or r_avg >= 120 else "good")
        ticks.append({"idx": i, "label": str(sl["timestamp"].iloc[0])[5:16], "avg_wh": round(r_avg, 0), "tone": tone})

    # Smart bucket sizing so charts stay crisp regardless of window
    bucket_size = 1 if days <= 1 else (6 if days <= 7 else (12 if days <= 14 else 24))
    series = _aggregate_series(scored, bucket_size)

    # 9-room sensor snapshot (latest interval vs window avg)
    latest = scored.iloc[-1]
    rooms: List[Dict[str, Any]] = []
    for r in ROOM_SENSORS:
        tid = r["id"]
        rid = r["rh_id"]
        if tid in scored.columns:
            cur_t = float(latest[tid])
            avg_t = float(scored[tid].mean())
            cur_rh = float(latest[rid]) if rid in scored.columns else 40.0
        else:
            cur_t, avg_t, cur_rh = float(latest["t_indoor_c"]), float(scored["t_indoor_c"].mean()), float(latest["rh_indoor_pct"])
        delta_t = cur_t - avg_t
        status = "warm" if delta_t >= 1.5 else ("cool" if delta_t <= -1.5 else "steady")
        rooms.append(
            {
                "id": tid,
                "rh_id": rid,
                "name": r["name"],
                "zone": r["zone"],
                "temp_c": round(cur_t, 1),
                "avg_temp_c": round(avg_t, 1),
                "delta_temp_c": round(delta_t, 1),
                "rh_pct": round(cur_rh, 1),
                "status": status,
            }
        )

    # Cluster shares
    clusters: List[Dict[str, Any]] = []
    for cid, grp in scored.groupby("cluster_id"):
        cid_int = int(cid)
        info = hub.cluster_labels.get(cid_int, {"name": f"Cluster {cid_int}", "description": "", "color": "#6f7c75"})
        clusters.append(
            {
                "cluster_id": cid_int,
                "name": info["name"],
                "description": info["description"],
                "color": info["color"],
                "count": int(len(grp)),
                "share_pct": round(len(grp) / len(scored) * 100.0, 1),
                "avg_wh": round(float(grp["appliances_wh"].mean()), 1),
                "avg_lights_wh": round(float(grp["lights_wh"].mean()), 1),
            }
        )
    clusters.sort(key=lambda x: x["count"], reverse=True)

    # Return all flagged intervals in window (up to 200) so badge & Jumps totals always match!
    anom_df = scored[anom_mask].sort_values("anomaly_score", ascending=False).head(200)
    anomalies: List[Dict[str, Any]] = []
    for _, row in anom_df.iterrows():
        tou = get_tou_band(int(row["hour"]))
        anomalies.append(
            {
                "timestamp": str(row["timestamp"]),
                "hour": int(row["hour"]),
                "minute": int(row["minute"]),
                "day_of_week": int(row["day_of_week"]),
                "actual_appliances_wh": round(float(row["appliances_wh"]), 1),
                "predicted_wh": round(float(row["predicted_wh"]), 1),
                "residual_wh": round(float(row["residual_wh"]), 1),
                "anomaly_type": str(row["anomaly_type"]),
                "anomaly_score": round(float(row["anomaly_score"]), 3),
                "cluster_id": int(row["cluster_id"]),
                "cluster_name": str(row["cluster_name"]),
                "tou_band": tou["band"],
                "tou_label": tou["label"],
                "lights_wh": round(float(row["lights_wh"]), 1),
                "t_indoor_c": round(float(row["t_indoor_c"]), 2),
                "rh_indoor_pct": round(float(row["rh_indoor_pct"]), 1),
                "t_outdoor_c": round(float(row["t_outdoor_c"]), 2),
                "rh_outdoor_pct": round(float(row["rh_outdoor_pct"]), 1),
                "windspeed_ms": round(float(row["windspeed_ms"]), 1),
                "pressure_mm_hg": round(float(row["pressure_mm_hg"]), 1),
                "visibility_km": round(float(row["visibility_km"]), 1),
                "t_dewpoint_c": round(float(row["t_dewpoint_c"]), 2),
                "lag_1_wh": round(float(row["lag_1_wh"]), 1),
                "rolling_mean_6_wh": round(float(row["rolling_mean_6_wh"]), 1),
                "rolling_std_6_wh": round(float(row["rolling_std_6_wh"]), 1),
            }
        )

    # Actionable savings recommendations scaled to 30-day month
    month_scale = 30.0 / max(1, days)
    peak_kwh_month = next((b["kwh"] for b in tou_breakdown if b["band"] == "peak"), 0.0) * month_scale
    shift_kwh = peak_kwh_month * 0.25
    shift_rate_gap = tariff_per_kwh * (1.45 - 0.75) if use_tou_tariff else 0.0
    standby_kwh_month = float((scored["appliances_wh"].quantile(0.25) * 6 * 6) / 1000.0) * 30.0 * 0.15

    recommendations = [
        {
            "id": "shift-peak",
            "title": "Shift 25% of 5–9 PM load past 10 PM",
            "detail": f"Move laundry or dishwasher runs out of peak hours ({peak_share:.1f}% of window energy).",
            "est_kwh_month": round(shift_kwh * 0.0, 1),
            "est_cost_month": round(shift_kwh * shift_rate_gap, 0),
            "priority": "high" if peak_share >= 24 else "med",
        },
        {
            "id": "trim-spikes",
            "title": f"Investigate {high_spikes} sudden high spikes",
            "detail": "Stagger heating, kettle, and dryer so they do not overlap inside one 10-minute slot.",
            "est_kwh_month": round(min(total_kwh * month_scale * 0.08, max(5.0, high_spikes * 0.6 * month_scale)), 1),
            "est_cost_month": round(min(total_kwh * month_scale * 0.08, max(5.0, high_spikes * 0.6 * month_scale)) * tariff_per_kwh, 0),
            "priority": "high" if high_spikes >= 15 else "med",
        },
        {
            "id": "overnight-base",
            "title": "Trim overnight standby draw",
            "detail": f"Lowest-quarter load averages {scored['appliances_wh'].quantile(0.25):.0f} Wh/10m — smart strips cut idle loads.",
            "est_kwh_month": round(standby_kwh_month, 1),
            "est_cost_month": round(standby_kwh_month * tariff_per_kwh, 0),
            "priority": "low",
        },
    ]

    return {
        "records_count": int(len(scored)),
        "window_days": days,
        "tariff_per_kwh": tariff_per_kwh,
        "use_tou_tariff": use_tou_tariff,
        "disclaimer": DISCLAIMER_TEXT,
        "model_sources": hub.status(),
        "kpis": {
            "total_kwh": round(total_kwh, 2),
            "avg_daily_kwh": round(avg_daily_kwh, 2),
            "avg_interval_wh": round(avg_interval_wh, 1),
            "predicted_kwh": round(pred_kwh, 2),
            "estimated_cost": round(active_cost, 2),
            "baseline_cost_flat": round(flat_cost, 2),
            "tou_diff": round(tou_diff, 2),
            "tou_diff_pct": round(tou_diff_pct, 1),
            "estimated_co2_kg": round(co2_kg, 2),
            "anomaly_count": anom_count,
            "anomaly_rate_pct": round(anom_rate, 2),
            "high_spike_count": high_spikes,
            "low_drop_count": low_drops,
            "peak_hour": peak_hour,
            "peak_hour_label": f"{peak_hour:02d}:00",
            "peak_interval_wh": round(peak_wh, 1),
            "mae_wh": fc.get("mae_wh"),
            "rmse_wh": fc.get("rmse_wh"),
            "r2": fc.get("r2"),
            "wape_pct": fc.get("wape_pct"),
            "interval_coverage_pct": fc.get("interval_coverage_pct"),
            "fit_status": fc.get("fit_status", "Balanced"),
            "co2_equiv": co2_equivalents(co2_kg),
        },
        "period_delta": period_delta,
        "usage_score": {
            "score": score_val,
            "label": score_label,
            "peak_share_pct": peak_share,
            "anomaly_rate_pct": round(anom_rate, 2),
            "ticks": ticks,
        },
        "tou_breakdown": tou_breakdown,
        "timeseries": series,
        "rooms": rooms,
        "clusters": clusters,
        "anomalies": anomalies,
        "recommendations": recommendations,
        "model_metrics": metrics,
        "feature_schema": {
            "forecast_features": hub.metadata.get("forecast_features", FORECAST_FEATURES),
            "anomaly_features": hub.metadata.get("anomaly_features", ANOMALY_FEATURES),
            "cluster_features": hub.metadata.get("cluster_features", CLUSTER_FEATURES),
        },
        "presets": _build_presets(_get_processed_df()),
    }


@app.post("/api/predict", response_model=PredictionResponse)
def predict(item: EnergyInput) -> PredictionResponse:
    res = hub.predict_single(item)
    tou = get_tou_band(item.hour)
    advice = build_insight(
        predicted_wh=res["predicted_wh"],
        actual_wh=item.actual_appliances_wh,
        is_anomaly=res["is_anomaly"],
        anomaly_type=res["anomaly_type"],
        cluster_name=res["cluster_name"],
        tou_band=tou["band"],
        hour=item.hour,
    )
    return PredictionResponse(
        **res,
        tou_band=tou["band"],
        tou_label=tou["label"],
        tou_mult=tou["mult"],
        insight=advice["insight"],
        recommended_action=advice["recommended_action"],
    )


@app.post("/api/what-if")
def what_if(req: WhatIfRequest) -> Dict[str, Any]:
    df = _get_processed_df().tail(7 * 144)
    hourly = df.groupby("hour")["appliances_wh"].mean()
    tou = get_tou_band(req.hour)
    mult = tou["mult"] if req.use_tou_tariff else 1.0

    # Daily profile simulation: cut target hour (and optionally shift 30% of peak hour to 02:00)
    daily_base_kwh = float((hourly * 6.0).sum() / 1000.0)
    hour_wh = float(hourly.get(req.hour, 100.0))
    daily_cut_kwh = (hour_wh * 6.0 / 1000.0) * (req.reduction_pct / 100.0)

    shift_bonus_cost = 0.0
    if req.shift_from_peak and req.use_tou_tariff and tou["band"] == "peak":
        shifted_kwh = (hour_wh * 6.0 / 1000.0) * (1.0 - req.reduction_pct / 100.0) * 0.5
        shift_bonus_cost = shifted_kwh * req.tariff_per_kwh * (1.45 - 0.75)

    base_cost = daily_base_kwh * req.tariff_per_kwh * mult
    cut_info = estimate_cost_and_co2(daily_cut_kwh, req.tariff_per_kwh, mult)
    monthly_kwh = round(daily_cut_kwh * 30.0, 2)
    monthly_cost = round((cut_info["cost"] + shift_bonus_cost) * 30.0, 2)
    monthly_co2 = round(cut_info["co2_kg"] * 30.0, 2)

    curve = []
    for h in range(24):
        b = float(hourly.get(h, 60.0))
        adj = b * (1.0 - req.reduction_pct / 100.0) if h == req.hour else b
        curve.append({"hour": f"{h:02d}:00", "baseline_wh": round(b, 1), "adjusted_wh": round(adj, 1)})

    return {
        "hour": req.hour,
        "tou_label": tou["label"],
        "rate_mult": mult,
        "baseline_hour_wh": round(hour_wh, 1),
        "adjusted_hour_wh": round(hour_wh * (1.0 - req.reduction_pct / 100.0), 1),
        "daily_savings_kwh": round(daily_cut_kwh, 3),
        "monthly_projection": {"kwh": monthly_kwh, "cost": monthly_cost, "co2_kg": monthly_co2},
        "co2_equiv": co2_equivalents(monthly_co2),
        "hourly_curve": curve,
    }


def _summarize_batch(results: List[Dict[str, Any]], tariff: float, use_tou: bool) -> Dict[str, Any]:
    total_wh = sum(r["actual_wh"] if r["actual_wh"] is not None else r["predicted_wh"] for r in results)
    total_cost = sum(
        ((r["actual_wh"] if r["actual_wh"] is not None else r["predicted_wh"]) / 1000.0)
        * tariff
        * (get_tou_band(r["hour"])["mult"] if use_tou else 1.0)
        for r in results
    )
    anomalies = sum(1 for r in results if r["is_anomaly"])
    return {
        "rows_scored": len(results),
        "anomaly_count": anomalies,
        "high_spike_count": sum(1 for r in results if r["anomaly_type"] == "high_spike"),
        "low_drop_count": sum(1 for r in results if r["anomaly_type"] == "low_drop"),
        "total_kwh": round(total_wh / 1000.0, 3),
        "estimated_cost": round(total_cost, 2),
        "results": results,
    }


@app.get("/api/demo-batch")
def demo_batch(
    tariff_per_kwh: float = Query(default=8.0, ge=0.0, le=100.0),
    use_tou_tariff: bool = Query(default=True),
) -> Dict[str, Any]:
    if not DEMO_CSV.exists():
        raise HTTPException(status_code=404, detail="demo_unseen_samples.csv not found. Run 00_data_prep_and_eda.ipynb.")
    df = pd.read_csv(DEMO_CSV)
    return _summarize_batch(hub.predict_batch_df(df), tariff_per_kwh, use_tou_tariff)


@app.post("/api/batch")
async def batch_upload(
    file: UploadFile = File(...),
    tariff_per_kwh: float = Query(default=8.0, ge=0.0, le=100.0),
    use_tou_tariff: bool = Query(default=True),
) -> Dict[str, Any]:
    raw_bytes = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not parse CSV: {exc}") from exc
    if df.empty:
        raise HTTPException(status_code=422, detail="Uploaded CSV has no rows.")
    if len(df) > 5000:
        raise HTTPException(status_code=422, detail="Please upload at most 5,000 rows per batch.")
    try:
        results = hub.predict_batch_df(df)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _summarize_batch(results, tariff_per_kwh, use_tou_tariff)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    days: int = Field(default=7, ge=1, le=120)
    tariff_per_kwh: float = Field(default=8.0, ge=0.0, le=100.0)
    use_tou_tariff: bool = Field(default=True)
    history: List[Dict[str, str]] = Field(default_factory=list)


@app.post("/api/ask")
def ask_assistant(req: AskRequest) -> Dict[str, Any]:
    ov = get_overview(tariff_per_kwh=req.tariff_per_kwh, days=req.days, use_tou_tariff=req.use_tou_tariff)
    executors = {
        "get_overview": lambda d, t, u: get_overview(tariff_per_kwh=t, days=d, use_tou_tariff=u),
        "predict": lambda payload: predict(EnergyInput(**payload)).model_dump(),
        "what_if": lambda h, pct, t, u, sh: what_if(
            WhatIfRequest(hour=h, reduction_pct=pct, tariff_per_kwh=t, use_tou_tariff=u, shift_from_peak=sh)
        ),
        "demo_batch": lambda t, u: demo_batch(tariff_per_kwh=t, use_tou_tariff=u),
        "reload_models": lambda: reload_models(),
    }
    try:
        return run_agent(req.question, ov, req.history, executors)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
