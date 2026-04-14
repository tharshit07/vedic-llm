import { useState, useEffect, useRef } from "react";

const API = "http://localhost:8000";

// ── Palette & Design Tokens ──────────────────────────────────────────────────
const styles = `
  @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,300;0,400;0,600;1,300;1,400&family=JetBrains+Mono:wght@300;400&display=swap');

  :root {
    --bg:       #0a0a0f;
    --surface:  #10101a;
    --border:   #1e1e2e;
    --accent:   #c8a96e;
    --accent2:  #7c6aff;
    --text:     #e8e4da;
    --muted:    #6b6880;
    --red:      #ff6b6b;
    --green:    #6bffb8;
    --chart-bg: #0d0d18;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'Cormorant Garamond', Georgia, serif;
    font-size: 17px;
    line-height: 1.7;
    min-height: 100vh;
  }

  /* Subtle star-field background */
  body::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
      radial-gradient(1px 1px at 10% 20%, rgba(200,169,110,0.3) 0%, transparent 100%),
      radial-gradient(1px 1px at 80% 15%, rgba(124,106,255,0.2) 0%, transparent 100%),
      radial-gradient(1px 1px at 45% 70%, rgba(200,169,110,0.15) 0%, transparent 100%),
      radial-gradient(1px 1px at 90% 80%, rgba(124,106,255,0.25) 0%, transparent 100%),
      radial-gradient(1px 1px at 20% 90%, rgba(200,169,110,0.2) 0%, transparent 100%);
    pointer-events: none;
    z-index: 0;
  }

  #root { position: relative; z-index: 1; }

  .app { display: grid; grid-template-columns: 280px 1fr; min-height: 100vh; }

  /* ── Sidebar ── */
  .sidebar {
    background: var(--surface);
    border-right: 1px solid var(--border);
    padding: 32px 20px;
    display: flex;
    flex-direction: column;
    gap: 32px;
    position: sticky;
    top: 0;
    height: 100vh;
    overflow-y: auto;
  }

  .logo {
    font-size: 22px;
    font-weight: 300;
    letter-spacing: 0.08em;
    color: var(--accent);
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .logo-symbol { font-size: 28px; }
  .logo-sub { font-size: 11px; color: var(--muted); letter-spacing: 0.15em; text-transform: uppercase; font-family: 'JetBrains Mono', monospace; margin-top: 2px; }

  .nav-section { display: flex; flex-direction: column; gap: 4px; }
  .nav-label { font-size: 10px; letter-spacing: 0.2em; text-transform: uppercase; color: var(--muted); font-family: 'JetBrains Mono', monospace; margin-bottom: 8px; }
  .nav-item {
    padding: 8px 12px;
    border-radius: 6px;
    cursor: pointer;
    font-size: 14px;
    color: var(--muted);
    transition: all 0.15s;
    display: flex;
    align-items: center;
    gap: 8px;
    letter-spacing: 0.02em;
  }
  .nav-item:hover { background: var(--border); color: var(--text); }
  .nav-item.active { background: rgba(200,169,110,0.12); color: var(--accent); }

  /* ── Main content ── */
  .main { padding: 40px 48px; display: flex; flex-direction: column; gap: 32px; }

  .page-header { border-bottom: 1px solid var(--border); padding-bottom: 20px; }
  .page-title { font-size: 32px; font-weight: 300; letter-spacing: 0.04em; }
  .page-title em { color: var(--accent); font-style: italic; }
  .page-sub { color: var(--muted); font-size: 14px; font-family: 'JetBrains Mono', monospace; margin-top: 4px; }

  /* ── Cards ── */
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 24px;
  }
  .card-title {
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    color: var(--accent);
    font-family: 'JetBrains Mono', monospace;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 8px;
  }

  /* ── Form elements ── */
  .form-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }
  .form-field { display: flex; flex-direction: column; gap: 6px; }
  .form-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.12em; color: var(--muted); font-family: 'JetBrains Mono', monospace; }
  .form-input {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px 14px;
    color: var(--text);
    font-family: 'Cormorant Garamond', serif;
    font-size: 15px;
    transition: border-color 0.15s;
    width: 100%;
  }
  .form-input:focus { outline: none; border-color: var(--accent); }
  .form-input::placeholder { color: var(--muted); }

  /* ── Buttons ── */
  .btn {
    padding: 12px 28px;
    border-radius: 6px;
    cursor: pointer;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    transition: all 0.2s;
    border: none;
  }
  .btn-primary {
    background: var(--accent);
    color: #0a0a0f;
  }
  .btn-primary:hover { background: #d4b87a; transform: translateY(-1px); }
  .btn-primary:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }
  .btn-ghost {
    background: transparent;
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .btn-ghost:hover { border-color: var(--accent); color: var(--accent); }

  /* ── Planet table ── */
  .planet-table { width: 100%; border-collapse: collapse; font-size: 14px; }
  .planet-table th {
    text-align: left;
    padding: 8px 12px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--muted);
    border-bottom: 1px solid var(--border);
  }
  .planet-table td { padding: 10px 12px; border-bottom: 1px solid rgba(30,30,46,0.5); }
  .planet-table tr:last-child td { border-bottom: none; }
  .planet-table tr:hover td { background: rgba(200,169,110,0.04); }

  .dignity-exalted  { color: var(--green); }
  .dignity-debi     { color: var(--red); }
  .dignity-own      { color: var(--accent); }
  .dignity-neutral  { color: var(--muted); }
  .retro-badge { font-size: 10px; color: var(--accent2); margin-left: 4px; }

  /* ── Yoga badges ── */
  .yoga-list { display: flex; flex-wrap: wrap; gap: 8px; }
  .yoga-badge {
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-family: 'JetBrains Mono', monospace;
    border: 1px solid;
  }
  .yoga-strong   { border-color: var(--green); color: var(--green); background: rgba(107,255,184,0.06); }
  .yoga-moderate { border-color: var(--accent); color: var(--accent); background: rgba(200,169,110,0.06); }
  .yoga-weak     { border-color: var(--muted); color: var(--muted); background: transparent; }

  /* ── Query section ── */
  .query-row { display: flex; gap: 12px; }
  .query-input {
    flex: 1;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 18px;
    color: var(--text);
    font-family: 'Cormorant Garamond', serif;
    font-size: 17px;
    transition: border-color 0.15s;
    resize: none;
  }
  .query-input:focus { outline: none; border-color: var(--accent); }
  .query-input::placeholder { color: var(--muted); font-style: italic; }

  /* ── Mode selector ── */
  .mode-tabs { display: flex; gap: 0; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; margin-bottom: 20px; }
  .mode-tab {
    flex: 1;
    padding: 10px;
    text-align: center;
    cursor: pointer;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted);
    background: transparent;
    border: none;
    transition: all 0.15s;
  }
  .mode-tab:hover { color: var(--text); background: var(--border); }
  .mode-tab.active { background: rgba(200,169,110,0.15); color: var(--accent); }

  /* ── Answer panel ── */
  .answer-panel {
    background: var(--chart-bg);
    border: 1px solid rgba(200,169,110,0.2);
    border-radius: 12px;
    padding: 28px;
    animation: fadeIn 0.4s ease;
  }
  .answer-text { font-size: 17px; line-height: 1.8; white-space: pre-wrap; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }

  /* ── Evidence cards ── */
  .evidence-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }
  .evidence-card {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px;
    font-size: 13px;
    line-height: 1.6;
    cursor: pointer;
    transition: border-color 0.15s;
  }
  .evidence-card:hover { border-color: var(--accent); }
  .evidence-card.chart-card  { border-left: 2px solid var(--accent); }
  .evidence-card.scripture-card { border-left: 2px solid var(--accent2); }
  .evidence-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    color: var(--muted);
    margin-bottom: 6px;
    display: flex;
    justify-content: space-between;
  }
  .evidence-snippet { color: var(--text); opacity: 0.8; }

  /* ── Score bar ── */
  .score-bar { height: 2px; background: var(--border); border-radius: 2px; margin-top: 8px; }
  .score-fill { height: 100%; border-radius: 2px; background: linear-gradient(90deg, var(--accent2), var(--accent)); }

  /* ── Loading ── */
  .loading-row { display: flex; align-items: center; gap: 12px; color: var(--muted); font-family: 'JetBrains Mono', monospace; font-size: 13px; }
  .spinner { width: 16px; height: 16px; border: 2px solid var(--border); border-top-color: var(--accent); border-radius: 50%; animation: spin 0.8s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* ── Stats row ── */
  .stats-row { display: flex; gap: 16px; }
  .stat-chip {
    padding: 6px 14px;
    background: var(--border);
    border-radius: 20px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: var(--muted);
    display: flex;
    gap: 6px;
    align-items: center;
  }
  .stat-chip b { color: var(--accent); }

  /* ── Error ── */
  .error-banner {
    background: rgba(255,107,107,0.08);
    border: 1px solid rgba(255,107,107,0.3);
    border-radius: 8px;
    padding: 12px 16px;
    color: var(--red);
    font-family: 'JetBrains Mono', monospace;
    font-size: 13px;
  }

  .divider { height: 1px; background: var(--border); }

  @media (max-width: 900px) {
    .app { grid-template-columns: 1fr; }
    .sidebar { display: none; }
    .main { padding: 24px 16px; }
    .form-grid { grid-template-columns: 1fr 1fr; }
    .evidence-grid { grid-template-columns: 1fr; }
  }
`;

// ── Planet display names ──────────────────────────────────────────────────────
const PLANET_GLYPHS = {
  sun: "☉", moon: "☽", mercury: "☿", venus: "♀", mars: "♂",
  jupiter: "♃", saturn: "♄", mean_node: "☊", ketu: "☋",
};
const PLANET_LABELS = {
  sun: "Sun", moon: "Moon", mercury: "Mercury", venus: "Venus",
  mars: "Mars", jupiter: "Jupiter", saturn: "Saturn",
  mean_node: "Rahu", ketu: "Ketu",
};

function dignityClass(d = "") {
  if (d.includes("Exalted"))     return "dignity-exalted";
  if (d.includes("Debilitated")) return "dignity-debi";
  if (d.includes("Own"))         return "dignity-own";
  return "dignity-neutral";
}

// ── Sub-components ────────────────────────────────────────────────────────────

function PlanetTable({ planets }) {
  if (!planets) return null;
  return (
    <table className="planet-table">
      <thead>
        <tr>
          <th>Planet</th><th>Sign</th><th>House</th>
          <th>Nakshatra</th><th>Dignity</th>
        </tr>
      </thead>
      <tbody>
        {Object.entries(planets).map(([k, p]) => (
          <tr key={k}>
            <td>
              <span style={{ color: "var(--accent)", marginRight: 6 }}>
                {PLANET_GLYPHS[k]}
              </span>
              {PLANET_LABELS[k] || k}
              {p.is_retrograde && <span className="retro-badge">℞</span>}
            </td>
            <td>{p.sign}</td>
            <td style={{ fontFamily: "JetBrains Mono", fontSize: 13 }}>
              {p.house}
            </td>
            <td style={{ fontSize: 13, color: "var(--muted)" }}>
              {p.nakshatra} P{p.pada}
            </td>
            <td className={dignityClass(p.dignity)} style={{ fontSize: 12 }}>
              {p.dignity?.split(" ")[0]}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function YogaBadges({ yogas }) {
  if (!yogas?.length) return <span style={{ color: "var(--muted)", fontSize: 13 }}>None detected</span>;
  return (
    <div className="yoga-list">
      {yogas.filter(y => y.present).map((y, i) => (
        <span
          key={i}
          className={`yoga-badge ${
            y.strength === "Strong" ? "yoga-strong" :
            y.strength?.includes("Weak") ? "yoga-weak" : "yoga-moderate"
          }`}
          title={y.classical_effect}
        >
          {y.name}
        </span>
      ))}
    </div>
  );
}

function EvidenceCards({ chartEvidence, scriptureEvidence }) {
  const all = [
    ...(chartEvidence || []).map(e => ({ ...e, source_type: "chart" })),
    ...(scriptureEvidence || []).map(e => ({ ...e, source_type: "scripture" })),
  ].sort((a, b) => (b.rrf_score || b.score) - (a.rrf_score || a.score));

  if (!all.length) return null;
  return (
    <div className="evidence-grid">
      {all.map((e, i) => (
        <div key={i} className={`evidence-card ${e.source_type}-card`}>
          <div className="evidence-meta">
            <span>
              {e.source_type === "chart"
                ? `📊 ${e.metadata?.chunk_type || "chart"} · ${e.metadata?.planet || e.metadata?.house ? `${e.metadata.planet || "house " + e.metadata.house}` : ""}`
                : `📜 ${e.metadata?.book || "scripture"} · p.${e.metadata?.page || "?"}`
              }
            </span>
            <span>{(e.rrf_score || e.score)?.toFixed(3)}</span>
          </div>
          <div className="evidence-snippet">
            {e.text?.slice(0, 160)}…
          </div>
          <div className="score-bar">
            <div className="score-fill" style={{ width: `${Math.min(100, (e.score || 0) * 100)}%` }} />
          </div>
        </div>
      ))}
    </div>
  );
}

// ── Main App ──────────────────────────────────────────────────────────────────

export default function App() {
  const [tab, setTab]           = useState("chart");    // chart | query
  const [queryMode, setQMode]   = useState("fusion");   // fusion | chart | scripture
  const [chartData, setChart]   = useState(null);
  const [loading, setLoading]   = useState(false);
  const [error, setError]       = useState("");
  const [question, setQuestion] = useState("");
  const [answer, setAnswer]     = useState(null);
  const [dbStats, setDbStats]   = useState(null);

  // Birth form state
  const [form, setForm] = useState({
    name: "", year: 1990, month: 6, day: 15,
    hour: 10, minute: 30, city: "Mumbai", nation: "IN",
  });

  // Fetch DB stats on mount
  useEffect(() => {
    fetch(`${API}/stats`)
      .then(r => r.json())
      .then(setDbStats)
      .catch(() => {});
  }, []);

  const updateForm = (k, v) => setForm(f => ({ ...f, [k]: v }));

  async function parseChart() {
    setLoading(true); setError("");
    try {
      const res = await fetch(`${API}/parse-chart`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...form, year: +form.year, month: +form.month, day: +form.day, hour: +form.hour, minute: +form.minute }),
      });
      if (!res.ok) { const e = await res.json(); throw new Error(e.detail); }
      const data = await res.json();
      setChart(data);
      setTab("query");
    } catch (e) { setError(e.message); }
    setLoading(false);
  }

  async function runQuery() {
    if (!question.trim()) return;
    setLoading(true); setError(""); setAnswer(null);
    try {
      let endpoint, body;
      if (queryMode === "fusion") {
        endpoint = "/fusion-query";
        body = { question, chart_name: chartData?.name || null };
      } else if (queryMode === "chart") {
        endpoint = "/query-chart";
        body = { question, chart_name: chartData?.name || "" };
      } else {
        endpoint = "/query-scriptures";
        body = { question };
      }
      const res = await fetch(`${API}${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) { const e = await res.json(); throw new Error(e.detail); }
      setAnswer(await res.json());
    } catch (e) { setError(e.message); }
    setLoading(false);
  }

  return (
    <>
      <style dangerouslySetInnerHTML={{ __html: styles }} />
      <div className="app">

        {/* ── Sidebar ── */}
        <aside className="sidebar">
          <div>
            <div className="logo">
              <span className="logo-symbol">🪐</span>
              <div>
                <div>VedicAstroLLM</div>
                <div className="logo-sub">Jyotish AI Platform</div>
              </div>
            </div>
          </div>

          <nav className="nav-section">
            <div className="nav-label">Workspace</div>
            <div className={`nav-item ${tab === "chart" ? "active" : ""}`} onClick={() => setTab("chart")}>
              ◎ Parse Chart
            </div>
            <div className={`nav-item ${tab === "query" ? "active" : ""}`} onClick={() => setTab("query")}>
              ✦ Ask Jyotisha
            </div>
          </nav>

          {chartData && (
            <div className="card" style={{ padding: "16px", background: "rgba(200,169,110,0.05)" }}>
              <div className="card-title" style={{ marginBottom: 12, fontSize: 10 }}>Active Chart</div>
              <div style={{ fontWeight: 600, fontSize: 16 }}>{chartData.name}</div>
              <div style={{ color: "var(--muted)", fontSize: 13, fontFamily: "JetBrains Mono" }}>
                Lagna: {chartData.lagna}
              </div>
              <div style={{ color: "var(--muted)", fontSize: 12, marginTop: 4 }}>
                {chartData.birth_date} · {chartData.birth_place}
              </div>
            </div>
          )}

          {dbStats && (
            <div style={{ marginTop: "auto" }}>
              <div className="nav-label">Vector DB</div>
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                <div className="stat-chip">Chart: <b>{dbStats.chart_chunks}</b> chunks</div>
                <div className="stat-chip">Scripture: <b>{dbStats.scripture_chunks}</b> chunks</div>
              </div>
            </div>
          )}
        </aside>

        {/* ── Main ── */}
        <main className="main">

          {/* ── Parse Chart Tab ── */}
          {tab === "chart" && (
            <>
              <div className="page-header">
                <div className="page-title">Parse <em>Natal Chart</em></div>
                <div className="page-sub">Enter birth details to calculate Vedic (Sidereal/Lahiri) chart</div>
              </div>

              <div className="card">
                <div className="card-title">◈ Birth Details</div>
                <div className="form-grid">
                  {[
                    { k: "name",   label: "Name",       type: "text",   placeholder: "Full name" },
                    { k: "city",   label: "Birth City",  type: "text",   placeholder: "Mumbai" },
                    { k: "nation", label: "Country Code",type: "text",   placeholder: "IN" },
                    { k: "year",   label: "Year",        type: "number", placeholder: "1990" },
                    { k: "month",  label: "Month",       type: "number", placeholder: "6" },
                    { k: "day",    label: "Day",         type: "number", placeholder: "15" },
                    { k: "hour",   label: "Hour (24h)",  type: "number", placeholder: "10" },
                    { k: "minute", label: "Minute",      type: "number", placeholder: "30" },
                  ].map(({ k, label, type, placeholder }) => (
                    <div className="form-field" key={k}>
                      <label className="form-label">{label}</label>
                      <input
                        className="form-input"
                        type={type}
                        placeholder={placeholder}
                        value={form[k]}
                        onChange={e => updateForm(k, e.target.value)}
                      />
                    </div>
                  ))}
                </div>
                <div style={{ marginTop: 24, display: "flex", gap: 12, alignItems: "center" }}>
                  <button className="btn btn-primary" onClick={parseChart} disabled={loading}>
                    {loading ? "Calculating…" : "Calculate Chart →"}
                  </button>
                  {loading && <div className="loading-row"><div className="spinner" /><span>Parsing with Swiss Ephemeris…</span></div>}
                </div>
                {error && <div className="error-banner" style={{ marginTop: 16 }}>Error: {error}</div>}
              </div>

              {chartData && (
                <>
                  <div className="card">
                    <div className="card-title">◉ Planetary Positions · {chartData.name}</div>
                    <PlanetTable planets={chartData.planets} />
                  </div>
                  <div className="card">
                    <div className="card-title">✦ Yogas Detected</div>
                    <YogaBadges yogas={chartData.yogas} />
                  </div>
                  <div style={{ textAlign: "right" }}>
                    <button className="btn btn-primary" onClick={() => setTab("query")}>
                      Ask Jyotisha about this chart →
                    </button>
                  </div>
                </>
              )}
            </>
          )}

          {/* ── Query Tab ── */}
          {tab === "query" && (
            <>
              <div className="page-header">
                <div className="page-title">Ask <em>Jyotisha</em></div>
                <div className="page-sub">
                  {chartData
                    ? `Active chart: ${chartData.name} · ${chartData.lagna} Lagna`
                    : "No chart loaded — scripture-only queries available"}
                </div>
              </div>

              <div className="card">
                <div className="card-title">◈ Query Mode</div>
                <div className="mode-tabs">
                  {[
                    { id: "fusion",     label: "⊕ Fusion (Chart + Scripture)" },
                    { id: "chart",      label: "◎ Chart Only" },
                    { id: "scripture",  label: "📜 Scripture Only" },
                  ].map(m => (
                    <button
                      key={m.id}
                      className={`mode-tab ${queryMode === m.id ? "active" : ""}`}
                      onClick={() => setQMode(m.id)}
                    >
                      {m.label}
                    </button>
                  ))}
                </div>

                <div className="query-row">
                  <textarea
                    className="query-input"
                    rows={3}
                    placeholder={
                      queryMode === "scripture"
                        ? "e.g. What does BPHS say about Jupiter in 9th house?"
                        : chartData
                          ? "e.g. What does my current dasha period indicate for career?"
                          : "Parse a chart first, or ask a scripture question…"
                    }
                    value={question}
                    onChange={e => setQuestion(e.target.value)}
                    onKeyDown={e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); runQuery(); } }}
                  />
                  <button className="btn btn-primary" onClick={runQuery} disabled={loading || !question.trim()} style={{ alignSelf: "flex-end", whiteSpace: "nowrap" }}>
                    {loading ? "…" : "Ask →"}
                  </button>
                </div>

                {loading && (
                  <div className="loading-row" style={{ marginTop: 16 }}>
                    <div className="spinner" />
                    <span>Retrieving · Fusing · Synthesising…</span>
                  </div>
                )}
                {error && <div className="error-banner" style={{ marginTop: 16 }}>Error: {error}</div>}
              </div>

              {answer && (
                <>
                  <div className="answer-panel">
                    <div className="card-title" style={{ marginBottom: 16 }}>
                      ✦ Jyotish Answer
                      {answer.total_evidence !== undefined && (
                        <span style={{ color: "var(--muted)", fontSize: 10, marginLeft: "auto" }}>
                          {answer.total_evidence} evidence chunks · RRF fused
                        </span>
                      )}
                    </div>
                    <div className="answer-text">{answer.answer}</div>
                  </div>

                  {(answer.chart_evidence?.length || answer.scripture_evidence?.length || answer.evidence?.length) && (
                    <div className="card">
                      <div className="card-title">
                        ◈ Evidence Retrieved
                        <span style={{ color: "var(--muted)", fontSize: 10, marginLeft: 8 }}>
                          {answer.source_type === "chart" ? "chart" : ""}
                          <span style={{ color: "var(--accent)" }}>▪</span> chart
                          <span style={{ color: "var(--accent2)", marginLeft: 8 }}>▪</span> scripture
                        </span>
                      </div>
                      <EvidenceCards
                        chartEvidence={answer.chart_evidence || (answer.evidence?.filter(e => e.source_type === "chart")) || []}
                        scriptureEvidence={answer.scripture_evidence || (answer.evidence?.filter(e => e.source_type === "scripture")) || []}
                      />
                    </div>
                  )}
                </>
              )}
            </>
          )}
        </main>
      </div>
    </>
  );
}
