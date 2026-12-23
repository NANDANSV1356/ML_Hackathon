"""Server-side Gemini tool-calling web agent for Project EcoEnergy.

Uses native Gemini functionDeclarations + functionResponse (preserving thoughtSignature/id).
Reads GEMINI_API_KEY strictly from env or backend/.env (never exposed to browser).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List

ENV_PATH = Path(__file__).resolve().parent / ".env"

MODEL_CHAIN = [
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
]

ALLOWED_TABS = {"overview", "analytics", "devices", "jumps", "predictor", "models", "batch"}
TAB_LABELS = {
    "overview": "Overview",
    "analytics": "Analytics",
    "devices": "Devices",
    "jumps": "Live ML → Jumps",
    "predictor": "Live ML → Check Reading",
    "models": "Live ML → Accuracy",
    "batch": "Live ML → Upload CSV",
}
ALLOWED_WINDOWS = [1, 7, 14, 30]
ALLOWED_PRESETS = {"night_quiet", "day_normal", "evening_peak", "low_drop"}

TOOL_DECLARATIONS: List[Dict[str, Any]] = [
    {
        "name": "navigate_tab",
        "description": "Switch the active dashboard page: 'overview' (illustrated house simulation), 'analytics' (daily projection), 'devices' (appliance switches), 'jumps' (Live ML forecast & jumps), 'predictor' (Check Reading), 'models' (Accuracy), 'batch' (Upload CSV).",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "tab": {"type": "STRING", "enum": ["overview", "analytics", "devices", "jumps", "predictor", "models", "batch"]},
            },
            "required": ["tab"],
        },
    },
    {
        "name": "set_dashboard_settings",
        "description": "Change dashboard time window (1=24h, 7=7d, 14=14d, 30=30d), electricity price per kWh, peak-hours vs flat pricing, or light/dark mode.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "days": {"type": "INTEGER", "description": "Window length in days: 1, 7, 14, or 30."},
                "tariff_per_kwh": {"type": "NUMBER", "description": "Electricity price in rupees per kWh (0 to 100)."},
                "use_tou_tariff": {"type": "BOOLEAN", "description": "True for peak hours (5-9 PM higher), False for flat price."},
                "theme": {"type": "STRING", "enum": ["light", "dark"]},
            },
        },
    },
    {
        "name": "check_reading",
        "description": "Open Check & Plan and run all 3 live .pkl models on either a preset sample or custom values.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "preset": {
                    "type": "STRING",
                    "enum": ["night_quiet", "day_normal", "evening_peak", "low_drop"],
                    "description": "Optional real May 2016 sample preset.",
                },
                "hour": {"type": "INTEGER"},
                "lag_1_wh": {"type": "NUMBER"},
                "rolling_mean_6_wh": {"type": "NUMBER"},
                "lights_wh": {"type": "NUMBER"},
                "t_indoor_c": {"type": "NUMBER"},
                "t_outdoor_c": {"type": "NUMBER"},
                "actual_appliances_wh": {"type": "NUMBER"},
            },
        },
    },
    {
        "name": "simulate_savings",
        "description": "Open Check & Plan and run the What-If savings calculator for cutting energy at a target hour each day.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "hour": {"type": "INTEGER", "description": "Target hour 0-23 (e.g. 19 for 7 PM)."},
                "reduction_pct": {"type": "NUMBER", "description": "Percent reduction 0 to 60."},
                "shift_from_peak": {"type": "BOOLEAN", "description": "Also shift half of remaining peak load to night rate."},
            },
            "required": ["hour", "reduction_pct"],
        },
    },
    {
        "name": "run_demo_batch",
        "description": "Open Upload CSV and run the 12 real held-out May 2016 test rows through the 3 .pkl models.",
        "parameters": {"type": "OBJECT", "properties": {}},
    },
    {
        "name": "inspect_biggest_jump",
        "description": "Find the single biggest unusual spike/drop in the active window and open its details popup modal (or load it in Check & Plan).",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "mode": {"type": "STRING", "enum": ["modal", "lab"], "description": "'modal' opens the popup on Overview, 'lab' loads it in Check & Plan."},
            },
        },
    },
    {
        "name": "set_data_mode",
        "description": "Switch the main house dashboard between 'real' (actual UCI 374 dataset + .pkl predictions) and 'sim' (interactive solar/EV simulator), and optionally toggle simulation weather, EV charger, or playback.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "mode": {"type": "STRING", "enum": ["real", "sim"]},
                "weather": {"type": "STRING", "enum": ["sunny", "cloudy", "rainy"]},
                "ev_charger": {"type": "BOOLEAN"},
                "playing": {"type": "BOOLEAN"},
            },
            "required": ["mode"],
        },
    },
    {
        "name": "reload_models",
        "description": "Reload all 3 .pkl model files from disk into the live backend.",
        "parameters": {"type": "OBJECT", "properties": {}},
    },
]


def _load_api_key() -> str:
    val = os.environ.get("GEMINI_API_KEY", "").strip()
    if val:
        return val
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip() == "GEMINI_API_KEY":
                return v.strip().strip('"').strip("'")
    return ""


def _build_context_text(overview: Dict[str, Any]) -> str:
    k = overview.get("kpis", {})
    pd_delta = overview.get("period_delta", {})
    tou = overview.get("tou_breakdown", [])
    recs = overview.get("recommendations", [])
    anoms = overview.get("anomalies", [])[:4]
    fc = overview.get("model_metrics", {}).get("forecast", {})
    anom_m = overview.get("model_metrics", {}).get("anomaly", {})
    sev = anom_m.get("consensus_severity", {})
    clust_m = overview.get("model_metrics", {}).get("clustering", {})

    tou_txt = ", ".join(f"{b['label']}: {b['kwh']} kWh (₹{round(b['cost'])}, {b['share_pct']}%)" for b in tou)
    rec_txt = "; ".join(f"{r['title']} (~₹{r['est_cost_month']}/mo)" for r in recs)
    anom_txt = "; ".join(
        f"{a['timestamp']} actual {a['actual_appliances_wh']} Wh vs expected {a['predicted_wh']} Wh ({a['anomaly_type']})"
        for a in anoms
    )

    return (
        f"ACTIVE DASHBOARD: last {overview.get('window_days')} days "
        f"({'Peak hours' if overview.get('use_tou_tariff') else 'Flat price'} at ₹{overview.get('tariff_per_kwh')}/kWh)\n"
        f"- Total energy: {k.get('total_kwh')} kWh ({k.get('avg_daily_kwh')} kWh/day)\n"
        f"- Est. bill: ₹{k.get('estimated_cost')} | CO2: {k.get('estimated_co2_kg')} kg\n"
        f"- Busiest hour: {k.get('peak_hour_label')} (avg {k.get('peak_interval_wh')} Wh / 10 min)\n"
        f"- Unusual jumps: {k.get('anomaly_count')} ({k.get('high_spike_count')} high, {k.get('low_drop_count')} low)\n"
        f"- vs previous period: energy {pd_delta.get('kwh_pct', 0):+}%, bill {pd_delta.get('cost_pct', 0):+}%\n"
        f"- Time split: {tou_txt}\n"
        f"- Biggest jumps: {anom_txt}\n"
        f"- Saving tips: {rec_txt}\n"
        f"- 3 saved .pkl models: Forecast {fc.get('model_name')} (±{fc.get('mae_wh')} Wh avg miss, RMSE {fc.get('rmse_wh')} Wh, R2 {fc.get('r2')}); "
        f"Jump detector Isolation Forest ({anom_m.get('train_flag_pct')}%→{anom_m.get('contamination_pct')}%, {sev.get('confirmed_2plus_det', 0)} confirmed by 2+ checks); "
        f"Daily habits K-Means k=6 (test sil {clust_m.get('test_silhouette_score')}).\n"
        f"- Data note: Real UCI 374 dataset, one home in Belgium (2016). Alerts are guides, not fault proof."
    )


def _post_gemini(model_name: str, api_key: str, body_dict: Dict[str, Any]) -> Dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
    data = json.dumps(body_dict).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=22) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _snap_days(val: Any) -> int:
    try:
        n = int(val)
    except Exception:
        return 7
    return min(ALLOWED_WINDOWS, key=lambda w: abs(w - n))


def run_agent(
    question: str,
    overview: Dict[str, Any],
    history: List[Dict[str, str]] | None,
    executors: Dict[str, Callable[..., Any]],
) -> Dict[str, Any]:
    """Run up to 1 tool-calling round + 1 summary round against Gemini, returning answer + UI actions."""
    api_key = _load_api_key()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured in backend/.env.")

    state = {
        "days": int(overview.get("window_days", 7)),
        "tariff": float(overview.get("tariff_per_kwh", 8.0)),
        "use_tou": bool(overview.get("use_tou_tariff", True)),
        "overview": overview,
    }

    system_prompt = (
        "You are an interactive agent inside the EcoEnergy website (tabs: Overview, Analytics, Devices, and Live ML with Forecast/Jumps, Check Reading, Upload CSV, Accuracy; modes: 'real' UCI 374 replay and 'sim' solar/EV simulator). "
        "Whenever the user asks you to DO something on the site (switch page, change time window/price/theme, "
        "test a reading/spike, simulate savings, run the 12 test rows, inspect a jump, reload models), "
        "CALL the matching tool(s) immediately so the website updates live! "
        "For pure questions (like summarizing the week or explaining accuracy), answer directly using the live data below — no unnecessary tool calls. "
        "Keep every final reply very short, friendly, and in simple everyday English (2-4 short sentences or bullets, no heavy jargon). "
        "Always quote exact real numbers from tool outputs or live context, never fabricate fault causes.\n\n"
        + _build_context_text(overview)
    )

    contents: List[Dict[str, Any]] = []
    for msg in (history or [])[-6:]:
        role = "model" if msg.get("role") == "assistant" else "user"
        txt = str(msg.get("text", "")).strip()
        if txt:
            contents.append({"role": role, "parts": [{"text": txt[:800]}]})
    contents.append({"role": "user", "parts": [{"text": question.strip()[:1000]}]})

    def _call_with_fallback(req_contents: List[Dict[str, Any]], include_tools: bool = True) -> tuple[Dict[str, Any], str]:
        body: Dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": req_contents,
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 450},
        }
        if include_tools:
            body["tools"] = [{"functionDeclarations": TOOL_DECLARATIONS}]
        last_err = ""
        for model_name in MODEL_CHAIN:
            try:
                return _post_gemini(model_name, api_key, body), model_name
            except urllib.error.HTTPError as exc:
                last_err = f"HTTP {exc.code}"
                if exc.code in (404, 429, 500, 503):
                    continue
                raise RuntimeError(f"Gemini request failed ({exc.code}).") from exc
            except Exception as exc:
                last_err = str(exc)
                continue
        raise RuntimeError(f"Gemini is busy right now ({last_err}). Please try again.")

    def _execute_tool(name: str, args: Dict[str, Any], ui_actions: List[Dict[str, Any]]) -> Dict[str, Any]:
        if name == "navigate_tab":
            tab = str(args.get("tab", "overview"))
            if tab not in ALLOWED_TABS:
                tab = "overview"
            ui_actions.append({"type": "navigate", "tab": tab, "label": f"Opened {TAB_LABELS[tab]}"})
            return {"ok": True, "opened_tab": TAB_LABELS[tab]}

        if name == "set_dashboard_settings":
            changes: Dict[str, Any] = {"type": "set_settings"}
            bits = []
            if "days" in args and args["days"] is not None:
                state["days"] = _snap_days(args["days"])
                changes["days"] = state["days"]
                bits.append("24h" if state["days"] == 1 else f"{state['days']}d")
            if "tariff_per_kwh" in args and args["tariff_per_kwh"] is not None:
                try:
                    t = min(100.0, max(0.0, float(args["tariff_per_kwh"])))
                except Exception:
                    t = state["tariff"]
                state["tariff"] = t
                changes["tariff_per_kwh"] = t
                bits.append(f"₹{t:g}/kWh")
            if "use_tou_tariff" in args and args["use_tou_tariff"] is not None:
                state["use_tou"] = bool(args["use_tou_tariff"])
                changes["use_tou_tariff"] = state["use_tou"]
                bits.append("Peak hours" if state["use_tou"] else "Flat price")
            if args.get("theme") in {"light", "dark"}:
                changes["theme"] = args["theme"]
                bits.append(f"{args['theme']} mode")
            changes["label"] = "Set " + ", ".join(bits) if bits else "Updated settings"
            ui_actions.append(changes)
            ov = executors["get_overview"](state["days"], state["tariff"], state["use_tou"])
            state["overview"] = ov
            k = ov["kpis"]
            return {
                "ok": True,
                "applied": bits,
                "new_summary": {
                    "days": state["days"],
                    "total_kwh": k["total_kwh"],
                    "estimated_cost_inr": k["estimated_cost"],
                    "anomaly_count": k["anomaly_count"],
                    "peak_hour": k["peak_hour_label"],
                },
            }

        if name == "check_reading":
            presets = state["overview"].get("presets", {})
            preset_id = args.get("preset")
            payload: Dict[str, Any] = {}
            label_tag = "custom reading"
            if preset_id in ALLOWED_PRESETS and preset_id in presets:
                payload = {k: v for k, v in presets[preset_id].items() if k != "timestamp"}
                label_tag = preset_id.replace("_", " ")
            for field in ["hour", "lag_1_wh", "rolling_mean_6_wh", "lights_wh", "t_indoor_c", "t_outdoor_c", "actual_appliances_wh"]:
                if field in args and args[field] is not None:
                    payload[field] = args[field]
            res = executors["predict"](payload)
            ui_actions.append({
                "type": "check_reading",
                "payload": payload,
                "label": f"Checked {label_tag} → {res['predicted_wh']} Wh",
            })
            return {
                "ok": True,
                "preset": preset_id,
                "actual_wh": payload.get("actual_appliances_wh"),
                "predicted_wh": res["predicted_wh"],
                "expected_range_wh": [res["predicted_lower_wh"], res["predicted_upper_wh"]],
                "is_unusual": res["is_anomaly"],
                "type": res["anomaly_type"],
                "habit": res["cluster_name"],
                "plain_insight": res["insight"],
                "action_tip": res["recommended_action"],
            }

        if name == "simulate_savings":
            hr = min(23, max(0, int(args.get("hour", 19))))
            pct = min(60.0, max(0.0, float(args.get("reduction_pct", 20.0))))
            shift = bool(args.get("shift_from_peak", True))
            res = executors["what_if"](hr, pct, state["tariff"], state["use_tou"], shift)
            ui_actions.append({
                "type": "simulate_savings",
                "hour": hr,
                "reduction_pct": pct,
                "shift_from_peak": shift,
                "label": f"Simulated −{pct:g}% at {hr:02d}:00",
            })
            return {
                "ok": True,
                "hour": f"{hr:02d}:00",
                "reduction_pct": pct,
                "monthly_savings": res["monthly_projection"],
                "equivalents": res["co2_equiv"],
            }

        if name == "run_demo_batch":
            res = executors["demo_batch"](state["tariff"], state["use_tou"])
            ui_actions.append({
                "type": "show_batch",
                "data": res,
                "label": f"Ran {res['rows_scored']} test rows ({res['anomaly_count']} flagged)",
            })
            return {
                "ok": True,
                "rows_scored": res["rows_scored"],
                "flagged_jumps": res["anomaly_count"],
                "high_spikes": res["high_spike_count"],
                "low_drops": res["low_drop_count"],
                "total_kwh": res["total_kwh"],
                "estimated_cost_inr": res["estimated_cost"],
            }

        if name == "inspect_biggest_jump":
            anoms = state["overview"].get("anomalies", [])
            if not anoms:
                return {"ok": False, "message": "No jumps flagged in this window."}
            top = anoms[0]
            mode = "lab" if args.get("mode") == "lab" else "modal"
            ui_actions.append({
                "type": "open_modal" if mode == "modal" else "check_reading",
                "row": top if mode == "modal" else None,
                "payload": top if mode == "lab" else None,
                "label": f"Opened jump {top['timestamp'][5:16]} ({top['actual_appliances_wh']} Wh)",
            })
            return {
                "ok": True,
                "timestamp": top["timestamp"],
                "actual_wh": top["actual_appliances_wh"],
                "predicted_wh": top["predicted_wh"],
                "diff_wh": top["residual_wh"],
                "type": top["anomaly_type"],
                "habit": top["cluster_name"],
            }

        if name == "set_data_mode":
            mode = "sim" if args.get("mode") == "sim" else "real"
            act: Dict[str, Any] = {"type": "set_mode", "mode": mode}
            bits = ["Solar Sim" if mode == "sim" else "Real UCI data"]
            if args.get("weather") in {"sunny", "cloudy", "rainy"}:
                act["weather"] = args["weather"]
                bits.append(args["weather"])
            if "ev_charger" in args and args["ev_charger"] is not None:
                act["ev_charger"] = bool(args["ev_charger"])
                bits.append("EV on" if act["ev_charger"] else "EV off")
            if "playing" in args and args["playing"] is not None:
                act["playing"] = bool(args["playing"])
                bits.append("playing" if act["playing"] else "paused")
            act["label"] = ", ".join(bits)
            ui_actions.append(act)
            return {"ok": True, "mode": mode, "applied": bits}

        if name == "reload_models":
            res = executors["reload_models"]()
            ui_actions.append({"type": "reload_models", "label": "Reloaded 3/3 saved models"})
            return {"ok": True, "model_sources": res["model_sources"]}

        return {"ok": False, "error": f"Unknown tool: {name}"}

    # Turn 1: let Gemini decide whether to call tools or answer directly
    first_resp, used_model = _call_with_fallback(contents, include_tools=True)
    model_content = first_resp.get("candidates", [{}])[0].get("content", {})
    parts = model_content.get("parts", [])
    fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]

    if not fn_calls:
        answer = "".join(p.get("text", "") for p in parts).strip()
        return {
            "answer": answer or "I checked your live dashboard data — feel free to ask something more specific!",
            "actions": [],
            "model": used_model,
            "context_days": state["days"],
        }

    # Execute requested tools server-side & prepare functionResponse parts
    ui_actions: List[Dict[str, Any]] = []
    fn_resp_parts: List[Dict[str, Any]] = []
    for fc in fn_calls[:4]:
        name = fc.get("name", "")
        args = fc.get("args") or {}
        result = _execute_tool(name, args, ui_actions)
        fr: Dict[str, Any] = {"name": name, "response": result}
        if fc.get("id"):
            fr["id"] = fc["id"]
        fn_resp_parts.append({"functionResponse": fr})

    # Turn 2: echo exact model_content (keeps thoughtSignature!) + tool outputs so Gemini writes an honest summary
    turn2_contents = contents + [model_content, {"role": "user", "parts": fn_resp_parts}]
    try:
        second_resp, used_model = _call_with_fallback(turn2_contents, include_tools=False)
        s_parts = second_resp.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        answer = "".join(p.get("text", "") for p in s_parts).strip()
    except Exception:
        answer = ""

    if not answer:
        done_labels = ", ".join(a["label"] for a in ui_actions)
        answer = f"Done! I updated the dashboard for you: {done_labels}."

    return {
        "answer": answer,
        "actions": ui_actions,
        "model": used_model,
        "context_days": state["days"],
    }
