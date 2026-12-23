# EcoEnergy Dashboard UI

React + Vite + Recharts + Manrope frontend for Project EcoEnergy (Member 4 — UI).

## Run locally
```bash
cd frontend
npm install
npm run dev
```
Open the URL printed by Vite (default `http://localhost:5173`).

## What's included
- **Overview / Analytics / Devices** — Animated illustrated house (`public/house.webp`), SVG energy flow lines, playback bar (`1×`–`10×`), weather & night modes, and two switchable modes:
  - **`Real UCI`** (default) — connects to the backend `/api/overview`, `/api/eda`, and `/api/day-replay` endpoints to replay real 10-minute UCI Appliances Energy readings and ML forecasts.
  - **`Solar Sim`** — standalone interactive energy-balance simulator (`3.27 kW` usage / `2.25 kW` export at Sunny `12:30`; EV charger switches to grid import).
- **Live ML** — Forecast vs actual curve, flagged jumps review modal (`Mark reviewed` saved in `localStorage`), single-reading checker (`/api/predict`), savings planner (`/api/what-if`), batch CSV scoring (`/api/demo-batch`, `/api/batch`), and model accuracy/heatmap views.
- **Ask AI drawer** — Calls backend `POST /api/ask` (no API keys are stored in the frontend).
- **API proxy** — `vite.config.js` proxies `/api/*` to `http://127.0.0.1:8000`.
