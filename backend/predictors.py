"""Safe model loader & inference layer for Members 1, 2, and 3 (pickle .pkl, Real UCI schema)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from schema import (
    ANOMALY_FEATURES,
    CLUSTER_FEATURES,
    DEFAULT_CLUSTER_LABELS,
    FORECAST_FEATURES,
    EnergyInput,
    compute_engineered_row,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

RECOGNIZED_CSV_COLUMNS = {
    "appliances_wh",
    "Appliances",
    "lights_wh",
    "lights",
    "hour",
    "timestamp",
    "date",
    "t_indoor_c",
    "T1",
    "t_outdoor_c",
    "T_out",
    "lag_1_wh",
}


class EcoModelHub:
    """Loads M1/M2/M3 pickle (.pkl) Pipelines and exposes single + vectorized batch scoring."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self.forecast_model: Any = None
        self.anomaly_model: Any = None
        self.cluster_model: Any = None
        self.cluster_labels: Dict[int, Dict[str, str]] = DEFAULT_CLUSTER_LABELS.copy()
        self.metadata: Dict[str, Any] = {}
        self.interval_q10_log: float = -0.3371
        self.interval_q90_log: float = 0.2896
        self.reload()

    def reload(self) -> Dict[str, str]:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.forecast_model = self._safe_load("forecast_model.pkl")
        self.anomaly_model = self._safe_load("anomaly_model.pkl")
        self.cluster_model = self._safe_load("cluster_model.pkl")

        meta_path = self.models_dir / "metadata.json"
        if meta_path.exists():
            try:
                self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
                custom_labels = self.metadata.get("cluster_labels")
                if isinstance(custom_labels, dict):
                    self.cluster_labels = {int(k): v for k, v in custom_labels.items()}
            except Exception:
                self.metadata = {}

        metrics_path = self.models_dir.parent / "data" / "model_metrics.json"
        if metrics_path.exists():
            try:
                m_data = json.loads(metrics_path.read_text(encoding="utf-8"))
                fc = m_data.get("forecast", {})
                if "interval_q10_log" in fc and "interval_q90_log" in fc:
                    self.interval_q10_log = float(fc["interval_q10_log"])
                    self.interval_q90_log = float(fc["interval_q90_log"])
            except Exception:
                pass
        return self.status()

    def _safe_load(self, filename: str) -> Any:
        path = self.models_dir / filename
        if not path.exists():
            return None
        try:
            with path.open("rb") as fh:
                return pickle.load(fh)
        except Exception as exc:
            print(f"[EcoModelHub] Warning: failed to load {filename}: {exc}")
            return None

    def status(self) -> Dict[str, str]:
        return {
            "forecast": "pkl" if self.forecast_model is not None else "baseline_fallback",
            "anomaly": "pkl" if self.anomaly_model is not None else "baseline_fallback",
            "cluster": "pkl" if self.cluster_model is not None else "baseline_fallback",
        }

    def _item_to_eng(self, item: EnergyInput) -> Dict[str, float]:
        return compute_engineered_row(item.model_dump(exclude_none=True))

    def _conformal_bounds(self, pred_wh: float) -> tuple[float, float]:
        low = round(max(0.0, float(np.expm1(np.log1p(pred_wh) + self.interval_q10_log))), 1)
        high = round(max(pred_wh, float(np.expm1(np.log1p(pred_wh) + self.interval_q90_log))), 1)
        return low, high

    def _classify_anomaly_type(
        self, is_anomaly: bool, residual_wh: Optional[float], effective_wh: float, rolling_mean_6_wh: float
    ) -> str:
        if not is_anomaly:
            return "none"
        ref_resid = residual_wh if residual_wh is not None else (effective_wh - rolling_mean_6_wh)
        if ref_resid >= 45.0:
            return "high_spike"
        if ref_resid <= -35.0:
            return "low_drop"
        return "contextual_outlier"

    def predict_single(self, item: EnergyInput) -> Dict[str, Any]:
        eng = self._item_to_eng(item)
        f_cols = self.metadata.get("forecast_features", FORECAST_FEATURES)
        a_cols = self.metadata.get("anomaly_features", ANOMALY_FEATURES)
        c_cols = self.metadata.get("cluster_features", CLUSTER_FEATURES)

        if self.forecast_model is not None:
            f_df = pd.DataFrame([{c: eng.get(c, 0.0) for c in f_cols}])
            predicted_wh = round(max(0.0, float(self.forecast_model.predict(f_df)[0])), 2)
        else:
            predicted_wh = round(max(10.0, 0.6 * eng["lag_1_wh"] + 0.4 * eng["rolling_mean_6_wh"]), 2)
        pred_lower_wh, pred_upper_wh = self._conformal_bounds(predicted_wh)

        effective_wh = float(item.actual_appliances_wh) if item.actual_appliances_wh is not None else predicted_wh
        residual_wh = round(item.actual_appliances_wh - predicted_wh, 2) if item.actual_appliances_wh is not None else None
        rm6 = max(eng["rolling_mean_6_wh"], 15.0)

        baseline_resid = effective_wh - eng["rolling_mean_6_wh"]
        if self.anomaly_model is not None:
            a_row = {
                **eng,
                "appliances_wh": effective_wh,
                "log_appliances_wh": float(np.log1p(max(0.0, effective_wh))),
                "residual_wh": baseline_resid,
                "abs_residual_wh": abs(baseline_resid),
                "ratio_to_baseline": effective_wh / rm6,
            }
            a_df = pd.DataFrame([{c: a_row.get(c, 0.0) for c in a_cols}])
            pred = int(self.anomaly_model.predict(a_df)[0])
            is_anom = pred == -1
            if hasattr(self.anomaly_model, "decision_function"):
                raw_score = float(self.anomaly_model.decision_function(a_df)[0])
                score = round(min(1.0, max(0.0, 0.5 - raw_score)), 3)
            else:
                score = 0.85 if is_anom else 0.15
            reason = (
                "Flagged by Member 2 Isolation Forest (season-robust context + baseline residual)."
                if is_anom
                else "Within normal region of Member 2 Isolation Forest."
            )
        else:
            is_anom = abs(baseline_resid) >= 85.0 or effective_wh >= 320.0
            score = round(min(1.0, abs(baseline_resid) / 180.0), 3)
            reason = "Fallback threshold rule."

        anom_type = self._classify_anomaly_type(is_anom, residual_wh, effective_wh, eng["rolling_mean_6_wh"])

        if self.cluster_model is not None:
            c_row = {
                **eng,
                "appliances_wh": effective_wh,
                "log_appliances_wh": float(np.log1p(max(0.0, effective_wh))),
            }
            c_df = pd.DataFrame([{c: c_row.get(c, 0.0) for c in c_cols}])
            cid = int(self.cluster_model.predict(c_df)[0])
        else:
            cid = 0 if effective_wh < 60 else (1 if effective_wh < 110 else (2 if effective_wh < 200 else 3))

        c_info = self.cluster_labels.get(
            cid,
            {"name": f"Profile Cluster {cid}", "description": "Data-driven usage group.", "color": "#6f7c75"},
        )

        return {
            "predicted_wh": predicted_wh,
            "predicted_lower_wh": pred_lower_wh,
            "predicted_upper_wh": pred_upper_wh,
            "effective_wh": round(effective_wh, 2),
            "residual_wh": residual_wh,
            "is_anomaly": is_anom,
            "anomaly_type": anom_type,
            "anomaly_score": score,
            "anomaly_reason": reason,
            "cluster_id": cid,
            "cluster_name": c_info["name"],
            "cluster_description": c_info["description"],
            "cluster_color": c_info["color"],
        }

    def validate_csv_columns(self, df: pd.DataFrame) -> None:
        if not set(df.columns).intersection(RECOGNIZED_CSV_COLUMNS):
            raise ValueError(
                "CSV does not contain any recognized energy, sensor, or timestamp columns "
                "(expected e.g. appliances_wh/Appliances, lights_wh, hour, timestamp/date, T1, T_out, lag_1_wh)."
            )

    def score_dataframe_vectorized(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy().reset_index(drop=True)

        ts_col = "timestamp" if "timestamp" in out.columns else ("date" if "date" in out.columns else None)
        parsed_dt = pd.to_datetime(out[ts_col], errors="coerce") if ts_col else None
        if parsed_dt is not None and parsed_dt.notna().sum() >= 2 and not parsed_dt.is_monotonic_increasing:
            out["_sort_dt"] = parsed_dt
            out = out.sort_values("_sort_dt", kind="mergesort").drop(columns=["_sort_dt"]).reset_index(drop=True)
            parsed_dt = pd.to_datetime(out[ts_col], errors="coerce")

        if "hour" not in out.columns:
            out["hour"] = parsed_dt.dt.hour.fillna(12).astype(int) if parsed_dt is not None else 12
        if "minute" not in out.columns:
            out["minute"] = parsed_dt.dt.minute.fillna(0).astype(int) if parsed_dt is not None else 0
        if "day_of_week" not in out.columns:
            out["day_of_week"] = parsed_dt.dt.day_of_week.fillna(2).astype(int) if parsed_dt is not None else 2

        if "lights_wh" not in out.columns:
            out["lights_wh"] = pd.to_numeric(out["lights"], errors="coerce").fillna(0.0) if "lights" in out.columns else 0.0

        if "t_indoor_c" not in out.columns:
            t_cols = [c for c in ["T1", "T2", "T3", "T4", "T5", "T7", "T8", "T9"] if c in out.columns]
            out["t_indoor_c"] = out[t_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1).fillna(21.5) if t_cols else 21.5
        if "rh_indoor_pct" not in out.columns:
            rh_cols = [c for c in ["RH_1", "RH_2", "RH_3", "RH_4", "RH_5", "RH_7", "RH_8", "RH_9"] if c in out.columns]
            out["rh_indoor_pct"] = out[rh_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1).fillna(40.5) if rh_cols else 40.5

        if "t_outdoor_c" not in out.columns:
            out["t_outdoor_c"] = pd.to_numeric(out["T_out"], errors="coerce").fillna(8.0) if "T_out" in out.columns else 8.0
        if "rh_outdoor_pct" not in out.columns:
            out["rh_outdoor_pct"] = pd.to_numeric(out["RH_out"], errors="coerce").fillna(78.0) if "RH_out" in out.columns else 78.0
        if "windspeed_ms" not in out.columns:
            out["windspeed_ms"] = pd.to_numeric(out["Windspeed"], errors="coerce").fillna(4.0) if "Windspeed" in out.columns else 4.0
        if "pressure_mm_hg" not in out.columns:
            out["pressure_mm_hg"] = pd.to_numeric(out["Press_mm_hg"], errors="coerce").fillna(755.5) if "Press_mm_hg" in out.columns else 755.5
        if "visibility_km" not in out.columns:
            out["visibility_km"] = pd.to_numeric(out["Visibility"], errors="coerce").fillna(40.0) if "Visibility" in out.columns else 40.0
        if "t_dewpoint_c" not in out.columns:
            out["t_dewpoint_c"] = pd.to_numeric(out["Tdewpoint"], errors="coerce").fillna(4.0) if "Tdewpoint" in out.columns else 4.0

        actual_col = "appliances_wh" if "appliances_wh" in out.columns else ("Appliances" if "Appliances" in out.columns else None)
        if actual_col is not None:
            out["appliances_wh"] = pd.to_numeric(out[actual_col], errors="coerce")
        else:
            out["appliances_wh"] = np.nan

        # Leak-free shift(1) lags with baseline fallback (never .bfill() current row target!)
        y_ser = out["appliances_wh"]
        fallback_base = 65.0
        if y_ser.notna().sum() >= 2:
            if "lag_1_wh" not in out.columns:
                out["lag_1_wh"] = y_ser.shift(1).fillna(fallback_base)
            if "lag_2_wh" not in out.columns:
                out["lag_2_wh"] = y_ser.shift(2).fillna(out["lag_1_wh"])
            if "lag_3_wh" not in out.columns:
                out["lag_3_wh"] = y_ser.shift(3).fillna(out["lag_2_wh"])
            if "lag_6_wh" not in out.columns:
                out["lag_6_wh"] = y_ser.shift(6).fillna(out["lag_3_wh"])
            if "lag_144_wh" not in out.columns:
                out["lag_144_wh"] = y_ser.shift(144).fillna(out["lag_6_wh"])
            if "rolling_mean_6_wh" not in out.columns:
                out["rolling_mean_6_wh"] = y_ser.shift(1).rolling(6, min_periods=1).mean().fillna(fallback_base)
            if "rolling_med_6_wh" not in out.columns:
                out["rolling_med_6_wh"] = y_ser.shift(1).rolling(6, min_periods=1).median().fillna(out["rolling_mean_6_wh"])
            if "rolling_max_6_wh" not in out.columns:
                out["rolling_max_6_wh"] = y_ser.shift(1).rolling(6, min_periods=1).max().fillna(out["rolling_mean_6_wh"])
            if "rolling_std_6_wh" not in out.columns:
                out["rolling_std_6_wh"] = y_ser.shift(1).rolling(6, min_periods=1).std().fillna(18.0)
            if "rolling_mean_18_wh" not in out.columns:
                out["rolling_mean_18_wh"] = y_ser.shift(1).rolling(18, min_periods=1).mean().fillna(out["rolling_mean_6_wh"])
        else:
            if "lag_1_wh" not in out.columns:
                out["lag_1_wh"] = fallback_base
            if "rolling_mean_6_wh" not in out.columns:
                out["rolling_mean_6_wh"] = out["lag_1_wh"]
            if "rolling_std_6_wh" not in out.columns:
                out["rolling_std_6_wh"] = 18.0
            for idx_col in ["lag_2_wh", "lag_3_wh", "lag_6_wh", "lag_144_wh", "rolling_mean_18_wh"]:
                if idx_col not in out.columns:
                    out[idx_col] = out["rolling_mean_6_wh"]
            if "rolling_med_6_wh" not in out.columns:
                out["rolling_med_6_wh"] = out["rolling_mean_6_wh"]
            if "rolling_max_6_wh" not in out.columns:
                out["rolling_max_6_wh"] = np.maximum(out["lag_1_wh"], out["rolling_mean_6_wh"])

        if "is_weekend" not in out.columns:
            out["is_weekend"] = (pd.to_numeric(out["day_of_week"], errors="coerce").fillna(2) >= 5).astype(float)
        if "hour_sin" not in out.columns:
            h = pd.to_numeric(out["hour"], errors="coerce").fillna(12)
            out["hour_sin"] = np.sin(2 * np.pi * h / 24.0)
            out["hour_cos"] = np.cos(2 * np.pi * h / 24.0)
        if "nsm_sin" not in out.columns:
            h = pd.to_numeric(out["hour"], errors="coerce").fillna(12)
            m = pd.to_numeric(out["minute"], errors="coerce").fillna(0)
            nsm = h * 60.0 + m
            out["nsm_sin"] = np.sin(2 * np.pi * nsm / 1440.0)
            out["nsm_cos"] = np.cos(2 * np.pi * nsm / 1440.0)
        if "dow_sin" not in out.columns:
            d = pd.to_numeric(out["day_of_week"], errors="coerce").fillna(2)
            out["dow_sin"] = np.sin(2 * np.pi * d / 7.0)
            out["dow_cos"] = np.cos(2 * np.pi * d / 7.0)
        if "t_diff_in_out" not in out.columns:
            out["t_diff_in_out"] = out["t_indoor_c"] - out["t_outdoor_c"]
        if "rh_diff_in_out" not in out.columns:
            out["rh_diff_in_out"] = out["rh_indoor_pct"] - out["rh_outdoor_pct"]
        if "lag_delta_1_mean6" not in out.columns:
            out["lag_delta_1_mean6"] = out["lag_1_wh"] - out["rolling_mean_6_wh"]
        if "lag_diff_1_2" not in out.columns:
            out["lag_diff_1_2"] = out["lag_1_wh"] - out["lag_2_wh"]

        f_cols = self.metadata.get("forecast_features", FORECAST_FEATURES)
        if self.forecast_model is not None:
            preds = np.clip(self.forecast_model.predict(out[f_cols]), 0.0, None)
        else:
            preds = np.clip(0.6 * out["lag_1_wh"].values + 0.4 * out["rolling_mean_6_wh"].values, 10.0, None)
        out["predicted_wh"] = np.round(preds, 2)
        out["predicted_lower_wh"] = np.round(np.clip(np.expm1(np.log1p(preds) + self.interval_q10_log), 0.0, None), 1)
        out["predicted_upper_wh"] = np.round(np.maximum(preds, np.expm1(np.log1p(preds) + self.interval_q90_log)), 1)

        effective = np.where(out["appliances_wh"].notna(), out["appliances_wh"].values, out["predicted_wh"].values)
        resid = np.where(out["appliances_wh"].notna(), out["appliances_wh"].values - out["predicted_wh"].values, 0.0)
        rm6_safe = np.maximum(out["rolling_mean_6_wh"].values, 15.0)
        out["residual_wh"] = np.where(out["appliances_wh"].notna(), np.round(resid, 2), np.nan)
        out["effective_wh"] = effective

        a_cols = self.metadata.get("anomaly_features", ANOMALY_FEATURES)
        a_df = out.copy()
        a_df["appliances_wh"] = effective
        a_df["log_appliances_wh"] = np.log1p(np.maximum(0.0, effective))
        a_df["log_lights_wh"] = np.log1p(np.maximum(0.0, pd.to_numeric(a_df["lights_wh"], errors="coerce").fillna(0.0)))
        a_df["residual_wh"] = effective - out["rolling_mean_6_wh"].values
        a_df["abs_residual_wh"] = np.abs(a_df["residual_wh"])
        a_df["ratio_to_baseline"] = effective / rm6_safe

        if self.anomaly_model is not None:
            raw_pred = self.anomaly_model.predict(a_df[a_cols])
            is_anom = raw_pred == -1
            if hasattr(self.anomaly_model, "decision_function"):
                df_score = self.anomaly_model.decision_function(a_df[a_cols])
                scores = np.clip(0.5 - df_score, 0.0, 1.0)
            else:
                scores = np.where(is_anom, 0.85, 0.15)
        else:
            is_anom = (np.abs(a_df["residual_wh"].values) >= 85.0) | (effective >= 320.0)
            scores = np.clip(np.abs(a_df["residual_wh"].values) / 180.0, 0.0, 1.0)

        out["is_anomaly"] = is_anom
        out["anomaly_score"] = np.round(scores, 3)

        anom_types = []
        for flag, rv in zip(is_anom, a_df["residual_wh"].values):
            if not flag:
                anom_types.append("none")
            elif rv >= 45.0:
                anom_types.append("high_spike")
            elif rv <= -35.0:
                anom_types.append("low_drop")
            else:
                anom_types.append("contextual_outlier")
        out["anomaly_type"] = anom_types

        c_cols = self.metadata.get("cluster_features", CLUSTER_FEATURES)
        c_df = out.copy()
        c_df["appliances_wh"] = effective
        c_df["log_appliances_wh"] = np.log1p(np.maximum(0.0, effective))
        c_df["log_lights_wh"] = np.log1p(np.maximum(0.0, pd.to_numeric(c_df["lights_wh"], errors="coerce").fillna(0.0)))
        if self.cluster_model is not None:
            cids = self.cluster_model.predict(c_df[c_cols])
        else:
            cids = np.where(effective < 60, 0, np.where(effective < 110, 1, 2))
        out["cluster_id"] = cids.astype(int)
        out["cluster_name"] = [self.cluster_labels.get(int(c), {"name": f"Cluster {c}"})["name"] for c in cids]
        out["cluster_color"] = [self.cluster_labels.get(int(c), {"color": "#6f7c75"})["color"] for c in cids]

        return out

    def predict_batch_df(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        self.validate_csv_columns(df)
        scored = self.score_dataframe_vectorized(df)
        results: List[Dict[str, Any]] = []
        ts_col = "timestamp" if "timestamp" in scored.columns else ("date" if "date" in scored.columns else None)
        for idx, r in scored.iterrows():
            actual_val = None if pd.isna(r["appliances_wh"]) else round(float(r["appliances_wh"]), 1)
            resid_val = None if pd.isna(r["residual_wh"]) else round(float(r["residual_wh"]), 2)
            results.append(
                {
                    "row": int(idx) + 1,
                    "timestamp": str(r[ts_col]) if ts_col else f"Row {int(idx)+1}",
                    "hour": int(r["hour"]),
                    "day_of_week": int(r["day_of_week"]),
                    "actual_wh": actual_val,
                    "predicted_wh": round(float(r["predicted_wh"]), 2),
                    "predicted_lower_wh": float(r["predicted_lower_wh"]),
                    "predicted_upper_wh": float(r["predicted_upper_wh"]),
                    "residual_wh": resid_val,
                    "is_anomaly": bool(r["is_anomaly"]),
                    "anomaly_type": str(r["anomaly_type"]),
                    "anomaly_score": float(r["anomaly_score"]),
                    "cluster_id": int(r["cluster_id"]),
                    "cluster_name": str(r["cluster_name"]),
                    "cluster_color": str(r["cluster_color"]),
                }
            )
        return results
