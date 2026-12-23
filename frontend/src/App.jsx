import React, { useCallback, useEffect, useState } from "react";
import {
  Zap,
  Sun,
  Moon,
  Cloud,
  CloudRain,
  LayoutDashboard,
  ChartNoAxesCombined,
  Plug,
  Settings,
  House,
  UtilityPole,
  Play,
  Pause,
  RotateCcw,
  ChevronDown,
  Snowflake,
  CarFront,
  Lightbulb,
  WashingMachine,
  Refrigerator,
  X,
  ArrowUpRight,
  Download,
  Brain,
  Sparkles,
  Thermometer,
  AlertTriangle,
  Database,
  TrendingUp,
} from "lucide-react";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  ComposedChart,
  Line,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  ReferenceLine,
} from "recharts";
import { fetchDayReplay, fetchEda, fetchOverview } from "./api.js";
import LiveMLTab from "./components/LiveMLTab.jsx";
import InspectModal from "./components/InspectModal.jsx";
import AskDrawer from "./components/AskDrawer.jsx";
import Toast from "./components/Toast.jsx";

const devices = [
  ["Air conditioner", Snowflake, 1.5, "blue"],
  ["EV charger", CarFront, 3.6, "green"],
  ["Lighting", Lightbulb, 0.22, "gold"],
  ["Washing machine", WashingMachine, 1.2, "violet"],
  ["Refrigerator", Refrigerator, 0.18, "blue"],
];
const skies = [
  ["Sunny", Sun, 1],
  ["Cloudy", Cloud, 0.52],
  ["Rainy", CloudRain, 0.15],
];
const tabs = [
  ["Overview", LayoutDashboard],
  ["Analytics", ChartNoAxesCombined],
  ["Devices", Plug],
  ["Live ML", Brain],
];
const clock = (m) =>
  String(Math.floor(m / 60)).padStart(2, "0") +
  ":" +
  String(m % 60).padStart(2, "0");
const fmt = (n) => Math.abs(Number(n) || 0).toFixed(2);
const initial = [true, false, true, true, true];

function Icon({ icon: I, color }) {
  return (
    <span className={"icon " + color}>
      <I size={21} />
    </span>
  );
}

function Choice({ value, set, items, label, icon: I }) {
  const [open, setOpen] = useState(false);
  const current = items.find(([v]) => v === value)?.[1] ?? "";
  return (
    <div
      className="choice-wrap"
      tabIndex={-1}
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget)) setOpen(false);
      }}
      onKeyDown={(e) => {
        if (e.key === "Escape") setOpen(false);
      }}
    >
      <button
        type="button"
        className="choice-btn"
        aria-label={label}
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
      >
        {I && <I size={16} className="choice-ico" />}
        <span>{current}</span>
        <ChevronDown size={15} />
      </button>
      {open && (
        <div className="choice-menu" role="listbox" aria-label={label}>
          {items.map(([v, name]) => (
            <button
              key={v}
              type="button"
              role="option"
              aria-selected={v === value}
              className={"choice-opt " + (v === value ? "sel" : "")}
              onClick={() => {
                set(v);
                setOpen(false);
              }}
            >
              {name}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

function loadReviewed() {
  try {
    const a = JSON.parse(localStorage.getItem("eco.reviewed") || "[]");
    return new Set(Array.isArray(a) ? a : []);
  } catch {
    return new Set();
  }
}

export default function App() {
  // Default to REAL UCI 374 dataset replay; one-click switch keeps exact Solar Sim demo intact!
  const [mode, setMode] = useState("real");
  const [tab, page] = useState(0);
  const [dark, night] = useState(false);
  const [settings, show] = useState(false);

  // Simulation state (exact EcoEnergy-UI-Antigravity.zip values at 12:30 Sunny)
  const [time, tick] = useState(750);
  const [running, run] = useState(false);
  const [speed, pace] = useState(1);
  const [weather, sky] = useState(0);
  const [enabled, toggle] = useState(initial);
  const [capacity, size] = useState(5.6);
  const [rate, price] = useState(8);
  const [range, zoom] = useState(24);

  // Real UCI 374 day replay + 3 .pkl models + Gemini agent state
  const [days, setDays] = useState(7);
  const [useTou, setUseTou] = useState(true);
  const [overview, setOverview] = useState(null);
  const [eda, setEda] = useState(null);
  const [replay, setReplay] = useState(null);
  const [selectedDate, setSelectedDate] = useState("");
  const [replayIdx, setReplayIdx] = useState(75); // 12:30 default inside 144-slot real day
  const [mlLoading, setMlLoading] = useState(true);
  const [mlError, setMlError] = useState("");
  const [mlSubTab, setMlSubTab] = useState("forecast");
  const [seedInput, setSeedInput] = useState(null);
  const [simSeed, setSimSeed] = useState(null);
  const [batchSeed, setBatchSeed] = useState(null);
  const [modalRow, setModalRow] = useState(null);
  const [askOpen, setAskOpen] = useState(false);
  const [toastMsg, setToastMsg] = useState("");
  const [reviewedSet, setReviewedSet] = useState(loadReviewed);

  // Playback timer works cleanly for BOTH Real UCI 10-min intervals and Solar Sim
  useEffect(() => {
    if (!running) return;
    if (mode === "real") {
      const len = replay?.rows?.length || 144;
      const ms = Math.max(120, Math.round(700 / speed));
      const id = setInterval(() => setReplayIdx((i) => (i + 1) % len), ms);
      return () => clearInterval(id);
    }
    const id = setInterval(() => tick((t) => (t + speed * 2) % 1440), 200);
    return () => clearInterval(id);
  }, [running, speed, mode, replay]);

  useEffect(() => {
    const key = (e) => {
      if (e.key === "Escape") {
        show(false);
        setModalRow(null);
      }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);

  const loadML = useCallback(
    async (signal) => {
      setMlLoading(true);
      setMlError("");
      try {
        const [ov, ed, rp] = await Promise.all([
          fetchOverview({ tariff: rate, days, useTou, signal }),
          fetchEda(signal).catch(() => null),
          fetchDayReplay({ date: selectedDate, tariff: rate, useTou, signal }),
        ]);
        setOverview(ov);
        if (ed) setEda(ed);
        setReplay(rp);
        if (!selectedDate && rp?.date) setSelectedDate(rp.date);
        setReplayIdx((prev) => Math.min(prev, Math.max(0, (rp?.rows?.length || 1) - 1)));
      } catch (err) {
        if (err.name === "AbortError") return;
        setMlError(err.message || "Could not reach backend API");
      } finally {
        setMlLoading(false);
      }
    },
    [rate, days, useTou, selectedDate],
  );

  useEffect(() => {
    const c = new AbortController();
    loadML(c.signal);
    return () => c.abort();
  }, [loadML]);

  const toggleReview = useCallback((timestamp) => {
    setReviewedSet((prev) => {
      const next = new Set(prev);
      const marked = !next.has(timestamp);
      if (marked) next.add(timestamp);
      else next.delete(timestamp);
      try {
        localStorage.setItem("eco.reviewed", JSON.stringify([...next]));
      } catch {
        /* ignore */
      }
      setToastMsg(marked ? "Marked as reviewed" : "Reopened jump");
      return next;
    });
  }, []);

  const handleAgentActions = useCallback(
    async (actions) => {
      let ranReload = false;
      for (const act of actions) {
        if (act.type === "set_mode") {
          setMode(act.mode === "sim" ? "sim" : "real");
          if (act.weather === "sunny") sky(0);
          if (act.weather === "cloudy") sky(1);
          if (act.weather === "rainy") sky(2);
          if (act.ev_charger !== undefined) {
            toggle((prev) => prev.map((v, idx) => (idx === 1 ? act.ev_charger : v)));
          }
          if (act.playing !== undefined) run(act.playing);
          if (act.mode === "sim") page(0);
        } else if (act.type === "navigate") {
          if (act.tab === "overview") page(0);
          else if (act.tab === "analytics") page(1);
          else if (act.tab === "devices") page(2);
          else if (act.tab === "jumps") {
            page(3);
            setMlSubTab("forecast");
          } else if (act.tab === "predictor") {
            page(3);
            setMlSubTab("check");
          } else if (act.tab === "models") {
            page(3);
            setMlSubTab("accuracy");
          } else if (act.tab === "batch") {
            page(3);
            setMlSubTab("batch");
          }
        } else if (act.type === "set_settings") {
          if (act.days !== undefined) setDays(act.days);
          if (act.tariff_per_kwh !== undefined) price(act.tariff_per_kwh);
          if (act.use_tou_tariff !== undefined) setUseTou(act.use_tou_tariff);
          if (act.theme === "dark") night(true);
          if (act.theme === "light") night(false);
        } else if (act.type === "check_reading" && act.payload) {
          setSeedInput({ ...act.payload, _ts: Date.now() });
          page(3);
          setMlSubTab("check");
        } else if (act.type === "simulate_savings") {
          setSimSeed({
            hour: act.hour,
            reduction_pct: act.reduction_pct,
            _ts: Date.now(),
          });
          page(3);
          setMlSubTab("check");
        } else if (act.type === "show_batch" && act.data) {
          setBatchSeed(act.data);
          page(3);
          setMlSubTab("batch");
        } else if (act.type === "open_modal" && act.row) {
          setModalRow(act.row);
        } else if (act.type === "reload_models") {
          ranReload = true;
        }
      }
      if (ranReload) await loadML();
      setToastMsg(`Agent ran ${actions.length} action${actions.length === 1 ? "" : "s"}`);
    },
    [loadML],
  );

  // Exact Solar/EV simulation formula (verified: sunny 12:30 -> 3.27 kW usage, 2.25 kW export)
  function sample(m) {
    const h = m / 60,
      sunlight = Math.max(0, Math.sin((Math.PI * (h - 6)) / 12));
    const solar = capacity * skies[weather][2] * sunlight ** 1.7;
    const base =
      0.27 +
      0.06 * Math.cos(h * 3) +
      0.05 * Math.sin(h * 6) +
      0.85 * Math.exp(-((h - 8) ** 2) / 2) +
      1.45 * Math.exp(-((h - 19) ** 2) / 3);
    const loads = devices.map(([, , kw], i) =>
      enabled[i]
        ? kw * [0.35 + 0.65 * sunlight, 1, sunlight > 0.2 ? 0.4 : 1, 1, 1][i]
        : 0,
    );
    const usage = base + loads.reduce((a, b) => a + b, 0);
    return { m, solar, usage, loads, base, grid: usage - solar };
  }

  const simNow = sample(time);
  const simData = Array.from({ length: 97 }, (_, i) => sample(i * 15));
  const simTotal = (k) =>
    simData.slice(0, -1).reduce((s, r) => s + Math.max(0, r[k]) / 4, 0);

  // Real UCI 374 active interval
  const realRows = replay?.rows || [];
  const realNow = realRows[replayIdx] || null;
  const realActive = mode === "real";
  const activeTimeM = realActive ? realNow?.m ?? 750 : time;
  const day = activeTimeM >= 360 && activeTimeM < 1080;
  const chartStart =
    Math.min(Math.max(0, Math.floor(activeTimeM / 60 - range / 2)), 24 - range) *
    60;
  const realChartData = realRows.filter(
    (r) => r.m >= chartStart && r.m <= chartStart + range * 60,
  );
  const Weather = skies[weather][1];
  const livePklCount = overview
    ? Object.values(overview.model_sources || {}).filter((v) => v === "pkl").length
    : 0;
  const availableDays = (replay?.available_days || []).map((d) => [d, d.slice(5)]);

  function resetAll() {
    run(false);
    pace(1);
    zoom(24);
    price(8);
    if (realActive) {
      setReplayIdx(Math.min(75, Math.max(0, realRows.length - 1)));
      if (replay?.available_days?.length) {
        setSelectedDate(replay.available_days[replay.available_days.length - 1]);
      }
    } else {
      tick(750);
      sky(0);
      toggle(initial);
      size(5.6);
    }
  }

  function downloadCsv() {
    if (realActive && realRows.length) {
      const csv = [
        "Timestamp,Appliances Wh,Lights Wh,Predicted Wh,Total kW,Predicted kW,Outdoor C,Indoor C,Flagged,Habit",
        ...realRows.map((r) =>
          [
            r.timestamp,
            r.actual_wh,
            r.lights_wh,
            r.predicted_wh,
            r.total_kw,
            r.pred_kw,
            r.t_outdoor_c,
            r.t_indoor_c,
            r.is_anomaly,
            JSON.stringify(r.cluster_name),
          ].join(","),
        ),
      ].join("\n");
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
      a.download = `EcoEnergy-real-${replay.date}.csv`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 2000);
      setToastMsg(`Exported real day ${replay.date}`);
      return;
    }
    const csv = [
      "Time,Home kW,Solar kW,Grid kW (negative export)",
      ...simData
        .slice(0, -1)
        .map((r) =>
          [
            clock(r.m),
            r.usage.toFixed(3),
            r.solar.toFixed(3),
            r.grid.toFixed(3),
          ].join(","),
        ),
    ].join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = "EcoEnergy-simulation.csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    setToastMsg("Exported simulation CSV");
  }

  const controls = (
    <div className="controls">
      <button
        className="circle play"
        onClick={() => run(!running)}
        aria-label={running ? "Pause" : "Play"}
      >
        {running ? (
          <Pause size={17} fill="currentColor" />
        ) : (
          <Play size={17} fill="currentColor" />
        )}
      </button>
      <b className="time">{realActive ? realNow?.label ?? "12:30" : clock(time)}</b>
      {realActive ? (
        <input
          aria-label="Real 10-minute reading"
          type="range"
          min="0"
          max={Math.max(0, realRows.length - 1)}
          value={replayIdx}
          style={{
            "--pos":
              (replayIdx / Math.max(1, realRows.length - 1)) * 100 + "%",
          }}
          onChange={(e) => setReplayIdx(+e.target.value)}
        />
      ) : (
        <input
          aria-label="Time of day"
          type="range"
          min="0"
          max="1439"
          value={time}
          style={{ "--pos": (time / 1439) * 100 + "%" }}
          onChange={(e) => tick(+e.target.value)}
        />
      )}
      <Choice
        label="Playback speed"
        value={speed}
        set={pace}
        items={[1, 2, 5, 10].map((n) => [n, n + "×"])}
      />
      <i />
      {realActive ? (
        <Choice
          label="Real UCI day"
          icon={Database}
          value={selectedDate || replay?.date || ""}
          set={(d) => {
            setSelectedDate(d);
            setReplayIdx(0);
          }}
          items={availableDays.length ? availableDays : [["", "Loading"]]}
        />
      ) : (
        <Choice
          label="Weather"
          icon={Weather}
          value={weather}
          set={sky}
          items={skies.map(([s], i) => [i, s])}
        />
      )}
      <button
        className="circle"
        title="Reset"
        aria-label="Reset"
        onClick={resetAll}
      >
        <RotateCcw size={17} />
      </button>
    </div>
  );

  // House values switched cleanly between Real UCI (no fake solar!) and Solar Sim
  const pinTop = realActive
    ? { val: realNow ? `${fmt(realNow.pred_kw)} kW` : "—", ico: TrendingUp }
    : { val: `${fmt(simNow.solar)} kW`, ico: Sun };
  const pinRight = realActive
    ? { val: realNow ? `${fmt(realNow.total_kw)} kW` : "—", ico: House }
    : { val: `${fmt(simNow.usage)} kW`, ico: House };
  const pinBottom = realActive
    ? { val: realNow ? `${realNow.t_outdoor_c}°C` : "—", ico: Thermometer }
    : { val: `${fmt(simNow.grid)} kW`, ico: UtilityPole };
  const PinTopIco = pinTop.ico;
  const PinRightIco = pinRight.ico;
  const PinBottomIco = pinBottom.ico;

  const exporting = !realActive && simNow.grid < 0;

  return (
    <div className={dark ? "app dark" : "app"}>
      <header>
        <section>
          <strong>
            <span>
              <Zap fill="currentColor" size={22} />
            </span>
            EcoEnergy
          </strong>
          <nav>
            {tabs.map(([s, I], i) => (
              <button
                key={s}
                className={tab === i ? "active" : ""}
                onClick={() => {
                  page(i);
                  window.scrollTo({ top: 0 });
                }}
              >
                <I size={17} />
                {s}
              </button>
            ))}
          </nav>
          <aside>
            <button
              className="ml-ask-btn"
              onClick={() => setAskOpen(true)}
              aria-label="Ask AI Agent"
            >
              <Sparkles size={15} />
              <span>Ask AI</span>
            </button>
            <button
              className="circle"
              aria-label="Switch theme"
              onClick={() => night(!dark)}
            >
              {dark ? <Sun /> : <Moon />}
            </button>
            <button
              className="circle"
              aria-label="Settings"
              onClick={() => show(true)}
            >
              <Settings />
            </button>
          </aside>
        </section>
      </header>

            <main key={`${tab}-${realActive ? "r" : "s"}`} className="view-enter">
        <div className="heading">
          <h1>
            {
              [
                "Home overview",
                "Energy analytics",
                realActive ? "Rooms & meters" : "Home devices",
                "Real ML insights",
              ][tab]
            }
          </h1>

          <div className="head-right">
            {tab !== 3 && (
              <div className="mode-switch" role="group" aria-label="Data source mode">
                <button
                  type="button"
                  className={realActive ? "on" : ""}
                  onClick={() => {
                    run(false);
                    setMode("real");
                  }}
                >
                  Real UCI
                </button>
                <button
                  type="button"
                  className={!realActive ? "on" : ""}
                  onClick={() => {
                    run(false);
                    setMode("sim");
                  }}
                >
                  Solar Sim
                </button>
              </div>
            )}
            <span className="badge">
              <em />
              {tab === 3 || realActive
                ? mlError
                  ? "Backend offline"
                  : `Real UCI · ${livePklCount}/3 .pkl`
                : running
                  ? "Simulation running"
                  : "Simulation mode"}
            </span>
          </div>
        </div>

        {tab === 3 ? (
          <LiveMLTab
            overview={overview}
            eda={eda}
            days={days}
            setDays={setDays}
            tariff={rate}
            useTou={useTou}
            setUseTou={setUseTou}
            loading={mlLoading}
            error={mlError}
            onReload={loadML}
            subTab={mlSubTab}
            setSubTab={setMlSubTab}
            seedInput={seedInput}
            onClearSeed={() => setSeedInput(null)}
            simSeed={simSeed}
            onClearSimSeed={() => setSimSeed(null)}
            batchSeed={batchSeed}
            onClearBatchSeed={() => setBatchSeed(null)}
            onInspect={(row) => setModalRow(row)}
            reviewedSet={reviewedSet}
            onToggleReview={toggleReview}
          />
        ) : (
          <>
            {!tab ? (
              <article className="hero">
                <div
                  className={
                    "scene " +
                    (!day ? "night" : "") +
                    " sky" +
                    (realActive ? 0 : weather)
                  }
                >
                  <div className="visual">
                    <div
                      className={"house-glow " + (day ? "day" : "night")}
                      aria-hidden="true"
                    />
                    <img
                      src="/house.webp"
                      alt="A home with rooftop solar panels and an electric car"
                    />
                    <svg viewBox="0 0 720 380" aria-hidden="true">
                      {[
                        [
                          realActive ? realNow?.pred_kw || 0.4 : simNow.solar,
                          "M150 85 H295 L360 105",
                          "#efa522",
                        ],
                        [
                          realActive ? realNow?.total_kw || 0.4 : simNow.usage,
                          "M570 211 H488 L412 178",
                          "#08af78",
                        ],
                        [
                          realActive
                            ? realNow?.total_kw || 0.4
                            : Math.abs(simNow.grid),
                          "M150 280 H224 L279 225",
                          "#538ef2",
                        ],
                      ].map(([mag, d, c], i) => {
                        const dur = Math.max(
                          0.45,
                          Math.min(1.8, 1.5 - Math.min(mag, 6) * 0.17),
                        ).toFixed(2);
                        return (
                          <g key={d} stroke={c} fill="none">
                            <path d={d} strokeWidth="2" opacity=".6" />
                            <path
                              d={d}
                              strokeWidth="4"
                              strokeLinecap="round"
                              style={{ animationDuration: `${dur}s` }}
                              className={
                                "flow " + (i === 2 && exporting ? "out" : "")
                              }
                            />
                            <circle
                              cx={[360, 412, 279][i]}
                              cy={[105, 178, 225][i]}
                              r="6"
                              fill={c}
                              stroke="white"
                              strokeWidth="3"
                              className="node-pulse"
                            />
                          </g>
                        );
                      })}
                    </svg>
                    <span className="pin solar">
                      <PinTopIco />
                      {pinTop.val}
                    </span>
                    <span className="pin home">
                      <PinRightIco />
                      {pinRight.val}
                    </span>
                    <span className="pin grid">
                      <PinBottomIco />
                      {pinBottom.val}
                    </span>
                    {!realActive && weather === 2 && <div className="rain" />}
                    {realActive && realNow?.is_anomaly && (
                      <button
                        type="button"
                        className="spike-pill"
                        onClick={() =>
                          setModalRow({
                            ...realNow,
                            actual_appliances_wh: realNow.actual_wh,
                          })
                        }
                      >
                        <AlertTriangle size={14} />
                        {realNow.anomaly_type === "high_spike"
                          ? "High jump — Inspect"
                          : "Low drop — Inspect"}
                      </button>
                    )}
                  </div>

                  <div className="readings">
                    <h2>{realActive ? "Real home log" : "Energy flow"}</h2>
                    {realActive ? (
                      <>
                        <div className="reading">
                          <Icon icon={House} color="green" />
                          <div>
                            Actual usage
                            <b>
                              {realNow ? fmt(realNow.total_kw) : "—"}{" "}
                              <small>kW</small>
                            </b>
                          </div>
                        </div>
                        <div className="reading">
                          <Icon icon={TrendingUp} color="gold" />
                          <div>
                            ML forecast
                            <b>
                              {realNow ? fmt(realNow.pred_kw) : "—"}{" "}
                              <small>kW</small>
                            </b>
                          </div>
                        </div>
                        <div className="reading">
                          <Icon icon={Thermometer} color="blue" />
                          <div>
                            Outdoor · Lights
                            <b>
                              {realNow ? `${realNow.t_outdoor_c}°` : "—"}{" "}
                              <small>
                                {realNow ? `${realNow.lights_wh} Wh` : ""}
                              </small>
                            </b>
                          </div>
                        </div>
                      </>
                    ) : (
                      [
                        [House, "green", "Home usage", simNow.usage],
                        [Sun, "gold", "Solar generation", simNow.solar],
                        [
                          UtilityPole,
                          "blue",
                          exporting ? "Grid export" : "Grid import",
                          simNow.grid,
                        ],
                      ].map(([I, c, s, v]) => (
                        <div className="reading" key={c}>
                          <Icon icon={I} color={c} />
                          <div>
                            {s}
                            <b>
                              {fmt(v)} <small>kW</small>
                            </b>
                          </div>
                        </div>
                      ))
                    )}
                  </div>
                </div>
                {controls}
              </article>
            ) : (
              <article>{controls}</article>
            )}

            <div className={"lower tab" + tab}>
              {tab !== 2 && (
                <article className="panel">
                  <div className="row">
                    <h2>
                      {realActive
                        ? `Power trends (${replay?.date || "loading"})`
                        : "Power trends"}
                    </h2>
                    <Choice
                      label="Chart period"
                      value={range}
                      set={zoom}
                      items={[
                        [24, "24 hours"],
                        [12, "12 hours"],
                        [6, "6 hours"],
                      ]}
                    />
                  </div>
                  <div className="legend">
                    <span>{realActive ? "Actual usage" : "Home usage"}</span>
                    <span>
                      {realActive ? "ML forecast (.pkl)" : "Solar generation"}
                    </span>
                  </div>
                  <div className="chart">
                    <ResponsiveContainer>
                      {realActive ? (
                        <ComposedChart
                          data={realChartData}
                          margin={{ left: -18, right: 20, top: 10, bottom: 0 }}
                        >
                          <defs>
                            <linearGradient id="realFill" x2="0" y2="1">
                              <stop stopColor="#09b57c" stopOpacity=".24" />
                              <stop
                                offset="100%"
                                stopColor="#09b57c"
                                stopOpacity=".01"
                              />
                            </linearGradient>
                          </defs>
                          <CartesianGrid
                            vertical={false}
                            stroke="var(--line)"
                            strokeDasharray="4 4"
                          />
                          <XAxis
                            dataKey="m"
                            type="number"
                            domain={["dataMin", "dataMax"]}
                            ticks={Array.from(
                              { length: 7 },
                              (_, i) => chartStart + i * range * 10,
                            )}
                            tickFormatter={clock}
                            tickLine={false}
                            axisLine={false}
                            dy={7}
                          />
                          <YAxis width={52} axisLine={false} tickLine={false} />
                          <Tooltip
                            labelFormatter={clock}
                            formatter={(v) => fmt(v) + " kW"}
                            contentStyle={{
                              background: "var(--card)",
                              borderRadius: 12,
                              border: "1px solid var(--line)",
                            }}
                          />
                          <Area
                            name="Actual usage"
                            dataKey="total_kw"
                            type="monotone"
                            stroke="#09b57c"
                            strokeWidth={2.5}
                            fill="url(#realFill)"
                            isAnimationActive={false}
                          />
                          <Line
                            name="ML forecast"
                            dataKey="pred_kw"
                            type="monotone"
                            stroke="#efa522"
                            strokeWidth={2.2}
                            strokeDasharray="5 4"
                            dot={false}
                            isAnimationActive={false}
                          />
                          <ReferenceLine
                            x={activeTimeM}
                            stroke="var(--muted)"
                            strokeDasharray="4 4"
                          />
                        </ComposedChart>
                      ) : (
                        <AreaChart
                          data={simData.filter(
                            (r) =>
                              r.m >= chartStart && r.m <= chartStart + range * 60,
                          )}
                          margin={{ left: -20, right: 23, top: 10, bottom: 0 }}
                        >
                          <defs>
                            {["#09b57c", "#ffb128"].map((c, i) => (
                              <linearGradient
                                key={i}
                                id={"fill" + i}
                                x2="0"
                                y2="1"
                              >
                                <stop stopColor={c} stopOpacity=".26" />
                                <stop
                                  offset="100%"
                                  stopColor={c}
                                  stopOpacity=".01"
                                />
                              </linearGradient>
                            ))}
                          </defs>
                          <CartesianGrid
                            vertical={false}
                            stroke="var(--line)"
                            strokeDasharray="4 4"
                          />
                          <XAxis
                            dataKey="m"
                            type="number"
                            domain={["dataMin", "dataMax"]}
                            ticks={Array.from(
                              { length: 7 },
                              (_, i) => chartStart + i * range * 10,
                            )}
                            tickFormatter={clock}
                            tickLine={false}
                            axisLine={false}
                            dy={7}
                          />
                          <YAxis width={55} axisLine={false} tickLine={false} />
                          <Tooltip
                            labelFormatter={clock}
                            formatter={(v) => fmt(v) + " kW"}
                            contentStyle={{
                              background: "var(--card)",
                              borderRadius: 12,
                              border: "1px solid var(--line)",
                            }}
                          />
                          {["solar", "usage"].map((k, i) => (
                            <Area
                              key={k}
                              name={i ? "Home usage" : "Solar generation"}
                              dataKey={k}
                              type="monotone"
                              strokeWidth={2.7}
                              isAnimationActive={false}
                              stroke={i ? "#09b57c" : "#ffb128"}
                              fill={"url(#fill" + (1 - i) + ")"}
                            />
                          ))}
                          <ReferenceLine
                            x={time}
                            stroke="var(--muted)"
                            strokeDasharray="4 4"
                          />
                        </AreaChart>
                      )}
                    </ResponsiveContainer>
                  </div>
                </article>
              )}

              {tab === 1 ? (
                <article className="panel">
                  <h2>{realActive ? `Real day summary` : "Daily projection"}</h2>
                  {(realActive && replay
                    ? [
                        ["Appliances", `${replay.summary.appliances_kwh} kWh`],
                        ["Lighting", `${replay.summary.lights_kwh} kWh`],
                        ["ML forecast", `${replay.summary.predicted_kwh} kWh`],
                        ["Est. bill", `₹${replay.summary.estimated_cost}`],
                        ["CO₂ est.", `${replay.summary.co2_kg} kg`],
                        [
                          "Jumps flagged",
                          `${replay.summary.anomaly_count} (↑${replay.summary.high_spike_count} ↓${replay.summary.low_drop_count})`,
                        ],
                      ]
                    : [
                        ["Usage", fmt(simTotal("usage")) + " kWh"],
                        ["Solar output", fmt(simTotal("solar")) + " kWh"],
                        ["Grid import", fmt(simTotal("grid")) + " kWh"],
                        ["Import cost", "₹" + fmt(simTotal("grid") * rate)],
                      ]
                  ).map(([s, v]) => (
                    <div className="device" key={s}>
                      {s}
                      <b>{v}</b>
                    </div>
                  ))}
                  <button className="link" onClick={downloadCsv}>
                    <Download size={16} />
                    Export CSV
                  </button>
                </article>
              ) : realActive ? (
                <article className="panel">
                  <div className="row">
                    <h2>{tab ? "All 9 room sensors & meters" : "Real sensors"}</h2>
                    {!tab ? (
                      <button className="link" onClick={() => page(2)}>
                        All rooms <ArrowUpRight size={16} />
                      </button>
                    ) : (
                      <button
                        className="link"
                        onClick={() => {
                          setMode("sim");
                          page(0);
                        }}
                      >
                        Try virtual appliances <ArrowUpRight size={16} />
                      </button>
                    )}
                  </div>
                  {tab === 0 ? (
                    realNow ? (
                      <>
                        <div className="device">
                          <Icon icon={House} color="green" />
                          Appliances
                          <b>{realNow.actual_wh} Wh</b>
                        </div>
                        <div className="device">
                          <Icon icon={Lightbulb} color="gold" />
                          Lighting
                          <b>{realNow.lights_wh} Wh</b>
                        </div>
                        <div className="device">
                          <Icon icon={Thermometer} color="blue" />
                          {realNow.rooms?.[0]?.name || "Kitchen"}
                          <b>
                            {realNow.rooms?.[0]?.temp_c ?? realNow.t_indoor_c}°C
                          </b>
                        </div>
                        <p className="ml-muted" style={{ marginTop: 10 }}>
                          Habit: <strong>{realNow.cluster_name}</strong> · Switch
                          to <strong>Solar Sim</strong> for EV/AC toggles.
                        </p>
                      </>
                    ) : (
                      <p className="ml-muted" style={{ marginTop: 14 }}>
                        Loading real UCI 374 sensors…
                      </p>
                    )
                  ) : (
                    <div className="room-grid">
                      {(realNow?.rooms || []).map((rm) => (
                        <div className="room-card" key={rm.id}>
                          <span>
                            {rm.name} <small>{rm.id}</small>
                          </span>
                          <b>{rm.temp_c}°C</b>
                          <small>{rm.rh_pct}% RH · {rm.zone}</small>
                        </div>
                      ))}
                    </div>
                  )}
                </article>
              ) : (
                <article className="panel">
                  <div className="row">
                    <h2>{tab ? "Device controls" : "Devices"}</h2>
                    {!tab ? (
                      <button className="link" onClick={() => page(2)}>
                        View all <ArrowUpRight size={16} />
                      </button>
                    ) : (
                      <b>{fmt(simNow.usage)} kW total</b>
                    )}
                  </div>
                  {devices.slice(0, tab ? 5 : 3).map(([name, I, kw, c], i) => (
                    <div className="device" key={name}>
                      <Icon icon={I} color={c} />
                      {name}
                      <b>{fmt(simNow.loads[i])} kW</b>
                      <button
                        role="switch"
                        aria-checked={enabled[i]}
                        aria-label={name}
                        onClick={() =>
                          toggle(enabled.map((v, j) => (i === j ? !v : v)))
                        }
                      />
                    </div>
                  ))}
                  {!!tab && (
                    <div className="device">
                      Other household loads<b>{fmt(simNow.base)} kW</b>
                    </div>
                  )}
                </article>
              )}
            </div>
          </>
        )}

        <footer>
          {realActive || tab === 3
            ? "Real UCI Appliances Energy Prediction (ID 374, Belgium 2016, CC BY 4.0) · Live power converted: Wh/10m × 6 ÷ 1000 = kW · No solar panels in dataset"
            : "Simulated data · Power in kW · 1× plays 10 simulated minutes per second"}
        </footer>
      </main>

      {settings && (
        <div className="back" onClick={() => show(false)}>
          <article
            className="panel modal"
            role="dialog"
            aria-label="Settings"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="row">
              <h2>Dashboard settings</h2>
              <button
                className="circle"
                onClick={() => show(false)}
                aria-label="Close settings"
              >
                <X />
              </button>
            </div>
            Grid price · ₹{rate} per kWh
            <input
              aria-label="Grid price"
              type="range"
              min="1"
              max="20"
              value={rate}
              onChange={(e) => price(+e.target.value)}
            />
            Solar capacity (Solar Sim only) · {capacity} kW
            <input
              aria-label="Solar capacity"
              type="range"
              min="0"
              max="12"
              step=".1"
              value={capacity}
              onChange={(e) => size(+e.target.value)}
            />
            Costs exclude fixed fees and export credits.
          </article>
        </div>
      )}

      <InspectModal
        row={modalRow}
        onClose={() => setModalRow(null)}
        onOpenInLab={(row) => {
          setSeedInput({ ...row, _ts: Date.now() });
          page(3);
          setMlSubTab("check");
        }}
        reviewed={modalRow ? reviewedSet.has(modalRow.timestamp) : false}
        onToggleReview={toggleReview}
      />

      <AskDrawer
        open={askOpen}
        onClose={() => setAskOpen(false)}
        days={days}
        tariff={rate}
        useTou={useTou}
        onRunActions={handleAgentActions}
      />

      <Toast message={toastMsg} onClose={() => setToastMsg("")} />
    </div>
  );
}
