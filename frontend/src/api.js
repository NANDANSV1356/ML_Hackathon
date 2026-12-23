export async function fetchOverview({ tariff = 8, days = 7, useTou = true, signal } = {}) {
  const params = new URLSearchParams({
    tariff_per_kwh: String(tariff),
    days: String(days),
    use_tou_tariff: String(useTou),
  })
  const res = await fetch(`/api/overview?${params}`, { signal })
  if (!res.ok) throw new Error(`Overview HTTP ${res.status}`)
  return res.json()
}

export async function fetchEda(signal) {
  const res = await fetch('/api/eda', { signal })
  if (!res.ok) throw new Error(`EDA HTTP ${res.status}`)
  return res.json()
}

export async function fetchDayReplay({ date = '', tariff = 8, useTou = true, signal } = {}) {
  const params = new URLSearchParams({
    tariff_per_kwh: String(tariff),
    use_tou_tariff: String(useTou),
  })
  if (date) params.set('date', date)
  const res = await fetch(`/api/day-replay?${params}`, { signal })
  if (!res.ok) throw new Error(`Day replay HTTP ${res.status}`)
  return res.json()
}

export async function reloadModels() {
  const res = await fetch('/api/models/reload', { method: 'POST' })
  if (!res.ok) throw new Error(`Reload HTTP ${res.status}`)
  return res.json()
}

export async function runSinglePrediction(payload) {
  const res = await fetch('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || `Predict HTTP ${res.status}`)
  }
  return res.json()
}

export async function runWhatIf(payload) {
  const res = await fetch('/api/what-if', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!res.ok) throw new Error(`What-if HTTP ${res.status}`)
  return res.json()
}

export async function runDemoBatch({ tariff = 8, useTou = true } = {}) {
  const params = new URLSearchParams({ tariff_per_kwh: String(tariff), use_tou_tariff: String(useTou) })
  const res = await fetch(`/api/demo-batch?${params}`)
  if (!res.ok) throw new Error(`Demo batch HTTP ${res.status}`)
  return res.json()
}

export async function uploadBatchCsv(file, { tariff = 8, useTou = true } = {}) {
  const params = new URLSearchParams({ tariff_per_kwh: String(tariff), use_tou_tariff: String(useTou) })
  const fd = new FormData()
  fd.append('file', file)
  const res = await fetch(`/api/batch?${params}`, { method: 'POST', body: fd })
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || `Batch HTTP ${res.status}`)
  }
  return res.json()
}

export async function askAssistant({ question, days = 7, tariff = 8, useTou = true, history = [] }) {
  const res = await fetch('/api/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      days,
      tariff_per_kwh: tariff,
      use_tou_tariff: useTou,
      history,
    }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || `Assistant HTTP ${res.status}`)
  }
  return res.json()
}
