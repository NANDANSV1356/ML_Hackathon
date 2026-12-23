import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Check,
  Cpu,
  Download,
  FileUp,
  Play,
  RefreshCw,
  SlidersHorizontal,
  X,
} from "lucide-react";
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  reloadModels,
  runDemoBatch,
  runSinglePrediction,
  runWhatIf,
  uploadBatchCsv,
} from "../api.js";

const DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
const DEFAULT_FORM = {
  hour: 19,
  minute: 0,
  day_of_week: 2,
  lights_wh: 10,
  t_indoor_c: 22.0,
  rh_indoor_pct: 40.0,
  t_outdoor_c: 14.0,
  rh_outdoor_pct: 68.0,
  windspeed_ms: 3.5,
  pressure_mm_hg: 756.0,
  visibility_km: 40.0,
  t_dewpoint_c: 8.0,
  lag_1_wh: 90,
  rolling_mean_6_wh: 85,
  rolling_std_6_wh: 20,
  actual_appliances_wh: 120,
};

function fmtVal(n, dec = 1) {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
  return Number(n).toFixed(dec);
}

export default function LiveMLTab({
  overview,
  eda,
  days,
  setDays,
  tariff,
  useTou,
  setUseTou,
  loading,
  error,
  onReload,
  subTab,
  setSubTab,
  seedInput,
  onClearSeed,
  simSeed,
  onClearSimSeed,
  batchSeed,
  onClearBatchSeed,
  onInspect,
  reviewedSet,
  onToggleReview,
}) {
  const [form, setForm] = useState(DEFAULT_FORM);
  const [predRes, setPredRes] = useState(null);
  const [predBusy, setPredBusy] = useState(false);
  const [predErr, setPredErr] = useState("");

  const [simHour, setSimHour] = useState(19);
  const [simCut, setSimCut] = useState(20);
  const [simRes, setSimRes] = useState(null);

  const [batchData, setBatchData] = useState(null);
  const [batchBusy, setBatchBusy] = useState(false);
  const [batchErr, setBatchErr] = useState("");
  const [jumpFilter, setJumpFilter] = useState("all");
  const [reloading, setReloading] = useState(false);

  const runPred = async (payload = form) => {
    setPredBusy(true);
    setPredErr("");
    try {
      const cleanPayload = { ...payload };
      if (
        cleanPayload.actual_appliances_wh === "" ||
        cleanPayload.actual_appliances_wh === null ||
        Number.isNaN(Number(cleanPayload.actual_appliances_wh))
      ) {
        delete cleanPayload.actual_appliances_wh;
      }
      const r = await runSinglePrediction(cleanPayload);
      setPredRes(r);
    } catch (e) {
      setPredErr(e.message);
    } finally {
      setPredBusy(false);
    }
  };

  useEffect(() => {
    if (!seedInput) return;
    const next = {
      ...DEFAULT_FORM,
      hour: seedInput.hour ?? 19,
      minute: seedInput.minute ?? 0,
      day_of_week: seedInput.day_of_week ?? 2,
      lights_wh: seedInput.lights_wh ?? 10,
      t_indoor_c: seedInput.t_indoor_c ?? 22,
      rh_indoor_pct: seedInput.rh_indoor_pct ?? 40,
      t_outdoor_c: seedInput.t_outdoor_c ?? 14,
      rh_outdoor_pct: seedInput.rh_outdoor_pct ?? 68,
      windspeed_ms: seedInput.windspeed_ms ?? 3.5,
      pressure_mm_hg: seedInput.pressure_mm_hg ?? 756,
      visibility_km: seedInput.visibility_km ?? 40,
      t_dewpoint_c: seedInput.t_dewpoint_c ?? 8,
      lag_1_wh: seedInput.lag_1_wh ?? 90,
      rolling_mean_6_wh: seedInput.rolling_mean_6_wh ?? 85,
      rolling_std_6_wh: seedInput.rolling_std_6_wh ?? 20,
      actual_appliances_wh:
        seedInput.actual_appliances_wh ?? seedInput.actual_wh ?? 120,
    };
    setForm(next);
    runPred(next);
    onClearSeed?.();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seedInput]);

  useEffect(() => {
    if (!simSeed) return;
    if (simSeed.hour !== undefined) setSimHour(Number(simSeed.hour));
    if (simSeed.reduction_pct !== undefined)
      setSimCut(Number(simSeed.reduction_pct));
    onClearSimSeed?.();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [simSeed]);

  useEffect(() => {
    if (!batchSeed) return;
    setBatchData(batchSeed);
    setBatchErr("");
    onClearBatchSeed?.();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [batchSeed]);

  useEffect(() => {
    if (subTab === "check" && !predRes && !seedInput) {
      runPred(form);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [subTab]);

  useEffect(() => {
    if (subTab !== "check") return;
    let alive = true;
    runWhatIf({
      hour: simHour,
      reduction_pct: simCut,
      tariff_per_kwh: tariff,
      use_tou_tariff: useTou,
      shift_from_peak: true,
    })
      .then((d) => {
        if (alive) setSimRes(d);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [subTab, simHour, simCut, tariff, useTou]);

  const handleDemoBatch = async () => {
    setBatchBusy(true);
    setBatchErr("");
    try {
      setBatchData(await runDemoBatch({ tariff, useTou }));
    } catch (e) {
      setBatchErr(e.message);
    } finally {
      setBatchBusy(false);
    }
  };

  const handleUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBatchBusy(true);
    setBatchErr("");
    try {
      setBatchData(await uploadBatchCsv(file, { tariff, useTou }));
    } catch (ex) {
      setBatchErr(ex.message);
    } finally {
      setBatchBusy(false);
      e.target.value = "";
    }
  };

  const handleReloadModels = async () => {
    setReloading(true);
    try {
      await reloadModels();
      await onReload?.();
    } finally {
      setReloading(false);
    }
  };

  const exportBatch = () => {
    if (!batchData?.results?.length) return;
    const cols = [
      "row",
      "timestamp",
      "hour",
      "actual_wh",
      "predicted_wh",
      "residual_wh",
      "is_anomaly",
      "anomaly_type",
      "cluster_name",
    ];
    const csv = [
      cols.join(","),
      ...batchData.results.map((r) =>
        cols.map((c) => JSON.stringify(r[c] ?? "")).join(","),
      ),
    ].join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = "EcoEnergy-ML-batch.csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  };

  if (error && !overview) {
    return (
      <article className="panel ml-empty">
        <h2>Backend API unavailable</h2>
        <p>{error}</p>
        <p className="ml-muted">
          Run: <code>python -m uvicorn main:app --reload --port 8000</code>
        </p>
        <button className="ml-btn primary" onClick={onReload}>
          Retry connection
        </button>
      </article>
    );
  }
  if (!overview) {
    return (
      <article className="panel ml-empty">
        <p>Loading real UCI 374 readings and 3 .pkl models…</p>
      </article>
    );
  }

  const { kpis, timeseries, anomalies, clusters, model_metrics: metrics } =
    overview;
  const fc = metrics?.forecast || {};
  const anomM = metrics?.anomaly || {};
  const clustM = metrics?.clustering || {};
  const sev = anomM.consensus_severity || {};
  const clsRows = anomM.module3_classification?.results || [];
  const clsThr = anomM.module3_classification?.threshold_wh ?? 210;
  const sources = overview.model_sources || {};
  const heatmap = eda?.heatmap_7x24 || [];
  const maxHeat = Math.max(1, ...heatmap.flat());

  const filteredJumps = (anomalies || []).filter((r) => {
    if (jumpFilter === "high") return r.anomaly_type === "high_spike";
    if (jumpFilter === "low") return r.anomaly_type === "low_drop";
    if (jumpFilter === "open") return !reviewedSet.has(r.timestamp);
    return true;
  });

  const cmpRows = Object.entries(fc.comparison || {}).map(([name, m]) => ({
    name: name
      .replace(" (log1p)", "")
      .replace(" (Pois+Raw+Log+ET)", "")
      .replace("Regression", "Reg."),
    train: m.train_rmse_wh,
    cv: m.cv_rmse_wh,
    test: m.rmse_wh,
  }));

  return (
    <div className="ml-wrap">
      {/* Real ML toolbar */}
      <article className="controls ml-toolbar">
        <div className="ml-pills">
          {[
            ["forecast", "Forecast & Jumps", Activity],
            ["check", "Check Reading", SlidersHorizontal],
            ["batch", "Upload CSV", FileUp],
            ["accuracy", "Accuracy", Cpu],
          ].map(([id, label, I]) => (
            <button
              key={id}
              className={"ml-pill " + (subTab === id ? "active" : "")}
              onClick={() => setSubTab(id)}
            >
              <I size={15} />
              {label}
            </button>
          ))}
        </div>
        <div className="ml-right">
          <div className="ml-pills compact">
            {[1, 7, 14, 30].map((d) => (
              <button
                key={d}
                className={"ml-pill " + (days === d ? "active" : "")}
                onClick={() => setDays(d)}
              >
                {d === 1 ? "24h" : d + "d"}
              </button>
            ))}
          </div>
          <button
            className={"ml-pill " + (useTou ? "warn" : "")}
            onClick={() => setUseTou(!useTou)}
            title="Peak hours charge more 5–9 PM and less at night"
          >
            {useTou ? "Peak price" : "Flat price"}
          </button>
          <button
            className="circle"
            onClick={onReload}
            aria-label="Refresh real ML data"
            title="Refresh real ML data"
          >
            <RefreshCw size={16} className={loading ? "spin" : ""} />
          </button>
        </div>
      </article>

      {/* Honest KPI strip with matching pastel icon tiles */}
      <div className="ml-kpis">
        <article className="panel ml-kpi">
          <div className="ml-kpi-head">
            <span className="icon green sm"><Activity size={16} /></span>
            <span>Energy used ({days}d)</span>
          </div>
          <b>
            {fmtVal(kpis.total_kwh, 1)} <small>kWh</small>
          </b>
          <p>{fmtVal(kpis.avg_daily_kwh, 1)} kWh/day · UCI 374</p>
        </article>
        <article className="panel ml-kpi">
          <div className="ml-kpi-head">
            <span className="icon gold sm"><Download size={16} /></span>
            <span>Estimated bill</span>
          </div>
          <b>₹{Math.round(kpis.estimated_cost).toLocaleString("en-IN")}</b>
          <p>
            ₹{tariff}/kWh · {useTou ? "Peak hrs" : "Flat"} ·{" "}
            {fmtVal(kpis.estimated_co2_kg, 1)} kg CO₂
          </p>
        </article>
        <article className="panel ml-kpi">
          <div className="ml-kpi-head">
            <span className="icon coral sm"><AlertTriangle size={16} /></span>
            <span>Unusual jumps</span>
          </div>
          <b>{kpis.anomaly_count}</b>
          <p>
            {kpis.high_spike_count} high · {kpis.low_drop_count} low (
            {kpis.anomaly_rate_pct}%)
          </p>
        </article>
        <article className="panel ml-kpi">
          <div className="ml-kpi-head">
            <span className="icon blue sm"><Cpu size={16} /></span>
            <span>Avg forecast miss</span>
          </div>
          <b>
            ±{fmtVal(kpis.mae_wh, 2)} <small>Wh</small>
          </b>
          <p>
            per 10 min · R² {fmtVal(kpis.r2, 4)} ·{" "}
            {sources.forecast === "pkl" ? "pkl" : "fallback"}
          </p>
        </article>
      </div>

      {/* Subtab 1: Forecast & Jumps */}
      {subTab === "forecast" && (
        <div className="ml-grid">
          <article className="panel">
            <div className="row">
              <div>
                <h2>Real forecast vs actual</h2>
                <p className="ml-muted">
                  Multi-Loss Ens .pkl · Wh per 10-minute interval (not kW)
                </p>
              </div>
              <span className="ml-chip mint">
                80% range covers {fc.interval_coverage_pct ?? "—"}%
              </span>
            </div>
            <div className="ml-chart-lg">
              <ResponsiveContainer>
                <ComposedChart
                  data={timeseries}
                  margin={{ left: -12, right: 12, top: 10, bottom: 0 }}
                >
                  <CartesianGrid
                    vertical={false}
                    stroke="var(--line)"
                    strokeDasharray="4 4"
                  />
                  <XAxis
                    dataKey="label"
                    minTickGap={34}
                    tickLine={false}
                    axisLine={false}
                  />
                  <YAxis width={52} axisLine={false} tickLine={false} />
                  <Tooltip
                    formatter={(v, name) => [
                      v !== null && v !== undefined ? `${fmtVal(v, 1)} Wh` : "—",
                      name,
                    ]}
                    contentStyle={{
                      background: "var(--card)",
                      borderRadius: 12,
                      border: "1px solid var(--line)",
                    }}
                  />
                  <Area
                    dataKey="band_base"
                    stackId="b"
                    stroke="none"
                    fill="transparent"
                    isAnimationActive={false}
                  />
                  <Area
                    dataKey="band_range"
                    stackId="b"
                    name="Normal range"
                    stroke="none"
                    fill="#09b57c"
                    fillOpacity={0.14}
                    isAnimationActive={false}
                  />
                  <Line
                    dataKey="actual_wh"
                    name="Actual"
                    stroke="var(--ink)"
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                  <Line
                    dataKey="predicted_wh"
                    name="Predicted"
                    stroke="#09b57c"
                    strokeWidth={2}
                    strokeDasharray="5 4"
                    dot={false}
                    isAnimationActive={false}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </article>

          <article className="panel">
            <div className="row">
              <h2>Daily habits ({clusters.length})</h2>
              <span className="ml-muted">k-Means .pkl</span>
            </div>
            <div className="ml-habits">
              {clusters.map((c) => (
                <div className="ml-habit" key={c.cluster_id}>
                  <div className="row">
                    <span>{c.name}</span>
                    <b>{c.share_pct}%</b>
                  </div>
                  <div className="ml-bar">
                    <span
                      style={{
                        width: `${Math.max(3, c.share_pct)}%`,
                        background: c.color || "#09b57c",
                      }}
                    />
                  </div>
                  <small>{c.avg_wh} Wh avg · {c.count} intervals</small>
                </div>
              ))}
            </div>
          </article>

          <article className="panel ml-span2">
            <div className="row">
              <h2>Flagged jumps ({filteredJumps.length})</h2>
              <div className="ml-pills compact">
                {[
                  ["all", "All"],
                  ["high", "High"],
                  ["low", "Low"],
                  ["open", "Unreviewed"],
                ].map(([id, lbl]) => (
                  <button
                    key={id}
                    className={"ml-pill " + (jumpFilter === id ? "active" : "")}
                    onClick={() => setJumpFilter(id)}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>
            <div className="ml-table-scroll">
              <table className="ml-table">
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>Type</th>
                    <th className="r">Actual (Wh)</th>
                    <th className="r">Predicted (Wh)</th>
                    <th className="r">Diff</th>
                    <th>Habit</th>
                    <th>Status</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {filteredJumps.slice(0, 25).map((r) => {
                    const done = reviewedSet.has(r.timestamp);
                    const high = r.anomaly_type === "high_spike";
                    return (
                      <tr key={r.timestamp} onClick={() => onInspect(r)}>
                        <td>{r.timestamp.slice(5, 16)}</td>
                        <td>
                          <span className={"ml-chip " + (high ? "red" : "blue")}>
                            {high ? "↑ High" : "↓ Low"}
                          </span>
                        </td>
                        <td className="r">
                          <b>{r.actual_appliances_wh}</b>
                        </td>
                        <td className="r">{r.predicted_wh}</td>
                        <td className="r">
                          {r.residual_wh > 0 ? `+${r.residual_wh}` : r.residual_wh}
                        </td>
                        <td>{r.cluster_name}</td>
                        <td>
                          <span className={"ml-chip " + (done ? "mint" : "")}>
                            {done ? "Reviewed" : "Open"}
                          </span>
                        </td>
                        <td className="r">
                          <button
                            className="link"
                            onClick={(e) => {
                              e.stopPropagation();
                              onToggleReview(r.timestamp);
                            }}
                          >
                            {done ? "Reopen" : "Review"}
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                  {!filteredJumps.length && (
                    <tr>
                      <td colSpan={8} className="ml-muted">
                        No flagged jumps match this filter.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </article>
        </div>
      )}

      {/* Subtab 2: Live .pkl Prediction Checker & What-if Savings */}
      {subTab === "check" && (
        <div className="ml-two">
          <article className="panel ml-form">
            <div className="row">
              <h2>Check a 10-min reading</h2>
              <button
                className="ml-btn primary"
                disabled={predBusy}
                onClick={() => runPred(form)}
              >
                <Play size={14} /> {predBusy ? "Scoring…" : "Run 3 .pkl models"}
              </button>
            </div>
            <div className="ml-pills compact">
              {[
                ["night_quiet", "Quiet night"],
                ["day_normal", "Normal day"],
                ["evening_peak", "Evening jump"],
                ["low_drop", "Sudden drop"],
              ].map(([id, lbl]) => (
                <button
                  key={id}
                  className="ml-pill"
                  onClick={() => {
                    const p = overview.presets?.[id];
                    if (!p) return;
                    const next = { ...DEFAULT_FORM, ...p };
                    delete next.timestamp;
                    setForm(next);
                    runPred(next);
                  }}
                >
                  {lbl}
                </button>
              ))}
            </div>
            <div className="ml-fields">
              {[
                ["hour", "Hour (0–23)", 0, 23, 1],
                ["day_of_week", "Day (0=Mon)", 0, 6, 1],
                ["lag_1_wh", "Prev 10-min (Wh)", 0, 1100, 10],
                ["rolling_mean_6_wh", "Past 1h avg (Wh)", 0, 900, 5],
                ["lights_wh", "Lights (Wh)", 0, 70, 5],
                ["t_indoor_c", "Indoor (°C)", 10, 35, 0.5],
                ["t_outdoor_c", "Outdoor (°C)", -5, 35, 0.5],
                ["actual_appliances_wh", "Observed (Wh, optional)", 0, 1100, 10],
              ].map(([k, lbl, min, max, step]) => (
                <label className="ml-field" key={k}>
                  <span>{lbl}</span>
                  <input
                    type="number"
                    min={min}
                    max={max}
                    step={step}
                    placeholder={k === "actual_appliances_wh" ? "Leave blank to forecast only" : ""}
                    value={form[k] === null || form[k] === undefined ? "" : form[k]}
                    onChange={(e) => {
                      const raw = e.target.value;
                      setForm((f) => ({
                        ...f,
                        [k]:
                          k === "actual_appliances_wh" && raw === ""
                            ? ""
                            : Number(raw),
                      }));
                    }}
                  />
                </label>
              ))}
            </div>
            {predErr && <p className="ml-err">{predErr}</p>}
            <p className="ml-muted">
              Leave <strong>Observed</strong> blank for pure forecasting; otherwise Members 2 & 3 evaluate your entered reading.
            </p>
          </article>

          <article className="panel ml-form">
            <h2>Real-data savings planner</h2>
            <p className="ml-muted">
              Simulates reducing one hour daily using the last 7 real UCI days.
            </p>
            <label className="ml-slider">
              <div className="row">
                <span>Target hour</span>
                <b>{String(simHour).padStart(2, "0")}:00</b>
              </div>
              <input
                type="range"
                min={0}
                max={23}
                value={simHour}
                onChange={(e) => setSimHour(+e.target.value)}
              />
            </label>
            <label className="ml-slider">
              <div className="row">
                <span>Cut back by</span>
                <b>{simCut}%</b>
              </div>
              <input
                type="range"
                min={0}
                max={60}
                step={5}
                value={simCut}
                onChange={(e) => setSimCut(+e.target.value)}
              />
            </label>
            {simRes && (
              <>
                <div className="ml-kpis mini">
                  <div className="ml-mini">
                    <span>Monthly kWh</span>
                    <b>{simRes.monthly_projection.kwh}</b>
                  </div>
                  <div className="ml-mini">
                    <span>Monthly ₹</span>
                    <b className="accent">₹{simRes.monthly_projection.cost}</b>
                  </div>
                  <div className="ml-mini">
                    <span>CO₂ cut</span>
                    <b>{simRes.monthly_projection.co2_kg} kg</b>
                  </div>
                </div>
                <div className="ml-chart-sm">
                  <ResponsiveContainer>
                    <LineChart
                      data={simRes.hourly_curve}
                      margin={{ left: -16, right: 10, top: 8, bottom: 0 }}
                    >
                      <CartesianGrid
                        vertical={false}
                        stroke="var(--line)"
                        strokeDasharray="4 4"
                      />
                      <XAxis
                        dataKey="hour"
                        minTickGap={24}
                        tickLine={false}
                        axisLine={false}
                      />
                      <YAxis width={44} axisLine={false} tickLine={false} />
                      <Tooltip
                        formatter={(v) => `${fmtVal(v, 1)} Wh`}
                        contentStyle={{
                          background: "var(--card)",
                          borderRadius: 12,
                          border: "1px solid var(--line)",
                        }}
                      />
                      <Line
                        dataKey="baseline_wh"
                        name="Current"
                        stroke="var(--muted)"
                        strokeDasharray="4 4"
                        dot={false}
                        isAnimationActive={false}
                      />
                      <Line
                        dataKey="adjusted_wh"
                        name="Planned"
                        stroke="#09b57c"
                        strokeWidth={2.2}
                        dot={false}
                        isAnimationActive={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </>
            )}
          </article>

          {predRes && (
            <article className="panel ml-span2 ml-m3-wrap">
              <div className="row">
                <div>
                  <h2>All 3 members' predictions on your input</h2>
                  <p className="ml-muted">
                    Every team member's saved .pkl model runs live on the values above ({predRes.effective_wh} Wh evaluated).
                  </p>
                </div>
                <span className="ml-chip mint">
                  {predRes.tou_label} · {predRes.tou_mult}×
                </span>
              </div>

              <div
                className="ml-m3-grid"
                key={`${predRes.predicted_wh}-${predRes.effective_wh}-${predRes.cluster_id}`}
              >
                {/* Member 1: Forecasting */}
                <div className="ml-m3-card">
                  <div className="row">
                    <span className="ml-m3-role">
                      <span className="icon green sm"><Activity size={15} /></span>
                      Member 1 · Forecasting
                    </span>
                    <span className="ml-chip mint">
                      {sources.forecast === "pkl" ? "forecast_model.pkl" : "fallback"}
                    </span>
                  </div>
                  <div className="ml-m3-val">
                    <b>{predRes.predicted_wh} <small>Wh</small></b>
                    <span className="ml-muted">
                      ({fmtVal((predRes.predicted_wh * 6) / 1000, 2)} kW avg)
                    </span>
                  </div>
                  <div className="ml-m3-rows">
                    <div>
                      <span>80% normal range</span>
                      <strong>
                        {predRes.predicted_lower_wh}–{predRes.predicted_upper_wh} Wh
                      </strong>
                    </div>
                    <div>
                      <span>vs your observed</span>
                      <strong>
                        {predRes.residual_wh !== null && predRes.residual_wh !== undefined
                          ? `${predRes.residual_wh > 0 ? "+" : ""}${predRes.residual_wh} Wh`
                          : "— (forecast only)"}
                      </strong>
                    </div>
                  </div>
                </div>

                {/* Member 2: Anomaly / Jump Detection */}
                <div className="ml-m3-card">
                  <div className="row">
                    <span className="ml-m3-role">
                      <span className="icon coral sm"><AlertTriangle size={15} /></span>
                      Member 2 · Jump check
                    </span>
                    <span className="ml-chip mint">
                      {sources.anomaly === "pkl" ? "anomaly_model.pkl" : "fallback"}
                    </span>
                  </div>
                  <div className="ml-m3-val">
                    <span
                      className={
                        "ml-chip lg " +
                        (predRes.is_anomaly
                          ? predRes.anomaly_type === "high_spike"
                            ? "red"
                            : "blue"
                          : "mint")
                      }
                    >
                      {predRes.is_anomaly
                        ? predRes.anomaly_type === "high_spike"
                          ? "↑ High jump"
                          : predRes.anomaly_type === "low_drop"
                            ? "↓ Low drop"
                            : "Unusual pattern"
                        : "Normal reading"}
                    </span>
                    <span className="ml-muted">
                      Score {fmtVal(predRes.anomaly_score, 3)} / 1.0
                    </span>
                  </div>
                  <div className="ml-bar">
                    <span
                      style={{
                        width: `${Math.min(100, Math.max(4, (predRes.anomaly_score || 0) * 100))}%`,
                        background: predRes.is_anomaly
                          ? predRes.anomaly_type === "high_spike"
                            ? "#d65545"
                            : "#3a70d1"
                          : "#09b57c",
                      }}
                    />
                  </div>
                  <small className="ml-muted">{predRes.anomaly_reason}</small>
                </div>

                {/* Member 3: Usage Habit Clustering */}
                <div className="ml-m3-card">
                  <div className="row">
                    <span className="ml-m3-role">
                      <span className="icon blue sm"><Cpu size={15} /></span>
                      Member 3 · Habit group
                    </span>
                    <span className="ml-chip mint">
                      {sources.cluster === "pkl" ? "cluster_model.pkl" : "fallback"}
                    </span>
                  </div>
                  <div className="ml-m3-val">
                    <span className="ml-m3-dot-name">
                      <i
                        className="ml-dot"
                        style={{ background: predRes.cluster_color || "#09b57c" }}
                      />
                      <b>{predRes.cluster_name}</b>
                    </span>
                  </div>
                  <div className="ml-m3-rows">
                    <div>
                      <span>Assigned group</span>
                      <strong>Cluster #{predRes.cluster_id}</strong>
                    </div>
                  </div>
                  <small className="ml-muted">{predRes.cluster_description}</small>
                </div>
              </div>

              <div className="ml-result">
                <p>
                  <strong>Summary:</strong> {predRes.insight}
                </p>
                <small>{predRes.recommended_action}</small>
              </div>
            </article>
          )}
        </div>
      )}

      {/* Subtab 3: Batch CSV Scoring */}
      {subTab === "batch" && (
        <article className="panel ml-form">
          <div className="row">
            <div>
              <h2>Batch CSV scoring</h2>
              <p className="ml-muted">
                Scores real held-out May 2016 rows or your own energy CSV.
              </p>
            </div>
            <div className="ml-pills compact">
              <button
                className="ml-btn primary"
                disabled={batchBusy}
                onClick={handleDemoBatch}
              >
                <Play size={14} /> Try 12 test rows
              </button>
              <label className="ml-btn">
                <FileUp size={14} /> Upload CSV
                <input
                  type="file"
                  accept=".csv,text/csv"
                  hidden
                  onChange={handleUpload}
                />
              </label>
              {batchData && (
                <button className="ml-btn" onClick={exportBatch}>
                  <Download size={14} /> Export
                </button>
              )}
            </div>
          </div>
          {batchErr && <p className="ml-err">{batchErr}</p>}
          {batchData && (
            <>
              <div className="ml-kpis mini4">
                <div className="ml-mini">
                  <span>Rows</span>
                  <b>{batchData.rows_scored}</b>
                </div>
                <div className="ml-mini">
                  <span>Flagged</span>
                  <b className="err">{batchData.anomaly_count}</b>
                </div>
                <div className="ml-mini">
                  <span>Total kWh</span>
                  <b>{batchData.total_kwh}</b>
                </div>
                <div className="ml-mini">
                  <span>Est. cost</span>
                  <b className="accent">₹{batchData.estimated_cost}</b>
                </div>
              </div>
              <div className="ml-table-scroll">
                <table className="ml-table">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Time</th>
                      <th className="r">Actual (Wh)</th>
                      <th className="r">Predicted (Wh)</th>
                      <th className="r">Diff</th>
                      <th>Habit</th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {batchData.results.map((r) => (
                      <tr key={r.row} onClick={() => onInspect(r)}>
                        <td>{r.row}</td>
                        <td>{r.timestamp}</td>
                        <td className="r">
                          <b>{r.actual_wh ?? "—"}</b>
                        </td>
                        <td className="r">{r.predicted_wh}</td>
                        <td className="r">
                          {r.residual_wh !== null
                            ? `${r.residual_wh > 0 ? "+" : ""}${r.residual_wh}`
                            : "—"}
                        </td>
                        <td>{r.cluster_name}</td>
                        <td>
                          <span
                            className={
                              "ml-chip " +
                              (r.is_anomaly
                                ? r.anomaly_type === "high_spike"
                                  ? "red"
                                  : "blue"
                                : "mint")
                            }
                          >
                            {r.is_anomaly
                              ? r.anomaly_type === "high_spike"
                                ? "↑ High"
                                : "↓ Low"
                              : "Normal"}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </article>
      )}

      {/* Subtab 4: Model Accuracy & Heatmap */}
      {subTab === "accuracy" && (
        <div className="ml-grid">
          <article className="panel ml-span2">
            <div className="row">
              <div>
                <h2>3 saved .pkl models (unseen May 2016 test)</h2>
                <p className="ml-muted">
                  No overfit demo model · chronological 80/20 split + 5-fold TimeSeriesSplit CV
                </p>
              </div>
              <button
                className="ml-btn"
                disabled={reloading}
                onClick={handleReloadModels}
              >
                <RefreshCw size={14} className={reloading ? "spin" : ""} />
                Reload .pkl files
              </button>
            </div>
            <div className="ml-kpis mini3">
              <div className="ml-mini">
                <span>1 · Forecast ({sources.forecast})</span>
                <b>RMSE {fc.rmse_wh} Wh</b>
                <small>
                  {fc.model_name} · MAE ±{fc.mae_wh} · R² {fc.r2} · Gap +
                  {fc.gap_tr_to_cv_pct}%
                </small>
              </div>
              <div className="ml-mini">
                <span>2 · Anomaly ({sources.anomaly})</span>
                <b>
                  {anomM.train_flag_pct}%→{anomM.contamination_pct}%
                </b>
                <small>
                  Unsupervised IF · {sev.confirmed_2plus_det ?? 0} confirmed (2+
                  checks) · {sev.watch_1_det ?? 0} watch
                </small>
              </div>
              <div className="ml-mini">
                <span>3 · Habits ({sources.cluster})</span>
                <b>Sil {clustM.test_silhouette_score}</b>
                <small>
                  {clustM.model_name} · Train {clustM.silhouette_score} · DB{" "}
                  {clustM.davies_bouldin}
                </small>
              </div>
            </div>
          </article>

          <article className="panel">
            <h2>Train vs CV vs test RMSE (Wh)</h2>
            <div className="ml-chart-sm">
              <ResponsiveContainer>
                <BarChart
                  data={cmpRows}
                  margin={{ left: -12, right: 8, top: 8, bottom: 26 }}
                >
                  <CartesianGrid
                    vertical={false}
                    stroke="var(--line)"
                    strokeDasharray="4 4"
                  />
                  <XAxis
                    dataKey="name"
                    angle={-18}
                    textAnchor="end"
                    interval={0}
                    tick={{ fontSize: 10 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <YAxis width={46} axisLine={false} tickLine={false} />
                  <Tooltip
                    formatter={(v) => `${fmtVal(v, 2)} Wh`}
                    contentStyle={{
                      background: "var(--card)",
                      borderRadius: 12,
                      border: "1px solid var(--line)",
                    }}
                  />
                  <Bar
                    dataKey="train"
                    name="Train"
                    fill="#94a3b8"
                    radius={[4, 4, 0, 0]}
                    isAnimationActive={false}
                  />
                  <Bar
                    dataKey="cv"
                    name="5-fold CV"
                    fill="#09b57c"
                    radius={[4, 4, 0, 0]}
                    isAnimationActive={false}
                  />
                  <Bar
                    dataKey="test"
                    name="Test"
                    fill="#efa522"
                    radius={[4, 4, 0, 0]}
                    isAnimationActive={false}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </article>

          <article className="panel">
            <h2>When power is highest (Wh/10m)</h2>
            <div className="ml-heatmap">
              {heatmap.map((row, d) => (
                <div className="ml-hm-row" key={DAYS[d]}>
                  <span>{DAYS[d]}</span>
                  {row.map((v, h) => {
                    const ratio = v / maxHeat;
                    const bg =
                      ratio >= 0.78
                        ? "#00895e"
                        : ratio >= 0.55
                          ? "#28b485"
                          : ratio >= 0.32
                            ? "#a8e6cf"
                            : "var(--line)";
                    return (
                      <div
                        key={h}
                        title={`${DAYS[d]} ${String(h).padStart(2, "0")}:00 · ${v} Wh`}
                        style={{ background: bg }}
                      />
                    );
                  })}
                </div>
              ))}
            </div>
          </article>

          {clsRows.length > 0 && (
            <article className="panel ml-span2">
              <h2>High-usage test (Train P90 ≥ {clsThr} Wh)</h2>
              <div className="ml-table-scroll">
                <table className="ml-table">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th className="r">Accuracy</th>
                      <th className="r">Precision</th>
                      <th className="r">Recall</th>
                      <th className="r">F1</th>
                      <th className="r">ROC-AUC</th>
                    </tr>
                  </thead>
                  <tbody>
                    {clsRows.map((m) => (
                      <tr key={m.model}>
                        <td>{m.model}</td>
                        <td className="r">{(m.accuracy * 100).toFixed(1)}%</td>
                        <td className="r">{(m.precision * 100).toFixed(1)}%</td>
                        <td className="r">{(m.recall * 100).toFixed(1)}%</td>
                        <td className="r">
                          <b>{m.f1.toFixed(3)}</b>
                        </td>
                        <td className="r">
                          {m.roc_auc !== undefined ? m.roc_auc.toFixed(3) : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </article>
          )}
        </div>
      )}
    </div>
  );
}
