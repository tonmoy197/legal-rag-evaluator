import { useState, useEffect, useCallback } from "react";
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  RadarChart, PolarGrid, PolarAngleAxis, Radar, PieChart, Pie, Cell, Legend
} from "recharts";
import {
  Scale, Search, FileText, AlertTriangle, CheckCircle, XCircle,
  RefreshCw, Activity, Globe, ChevronDown, ChevronUp, Zap
} from "lucide-react";

const API = "http://localhost:8000";

// ── colour tokens ─────────────────────────────────────────────────────────
const T = {
  gemini: "#0F6E56",
  gpt:    "#185FA5",
  warn:   "#BA7517",
  danger: "#A32D2D",
  ok:     "#3B6D11",
  muted:  "#888780",
  border: "rgba(0,0,0,0.1)",
};

const FAILURE_COLORS = {
  none:                              "#3B6D11",
  hallucination:                     "#A32D2D",
  cross_lingual_grounding_mismatch:  "#BA7517",
  outdated_pre_amendment_clause:     "#185FA5",
  partial_entailment:                "#533AB7",
};

// ── helpers ───────────────────────────────────────────────────────────────
const pct = (v) => `${(v * 100).toFixed(1)}%`;
const fmt2 = (v) => v?.toFixed(2) ?? "—";
const badge = (label, color) => (
  <span style={{
    fontSize: 11, fontWeight: 500, padding: "2px 8px",
    borderRadius: 999, background: color + "22", color,
    border: `1px solid ${color}44`,
  }}>{label}</span>
);

// ── MetricCard ────────────────────────────────────────────────────────────
function MetricCard({ label, value, sub, accent }) {
  return (
    <div style={{
      background: "var(--color-background-secondary)",
      borderRadius: 10, padding: "14px 16px", flex: 1, minWidth: 120,
    }}>
      <div style={{ fontSize: 12, color: "var(--color-text-secondary)", marginBottom: 4 }}>{label}</div>
      <div style={{ fontSize: 22, fontWeight: 500, color: accent || "var(--color-text-primary)" }}>{value}</div>
      {sub && <div style={{ fontSize: 11, color: "var(--color-text-secondary)", marginTop: 2 }}>{sub}</div>}
    </div>
  );
}

// ── JudgeScorePill ────────────────────────────────────────────────────────
function JudgeScorePill({ score }) {
  const color = score >= 0.7 ? T.ok : score >= 0.5 ? T.warn : T.danger;
  return (
    <div style={{
      display: "inline-flex", alignItems: "center", gap: 6,
      background: color + "18", border: `1px solid ${color}44`,
      borderRadius: 999, padding: "2px 10px",
    }}>
      <div style={{ width: 6, height: 6, borderRadius: 3, background: color }} />
      <span style={{ fontSize: 13, fontWeight: 500, color }}>{fmt2(score)}</span>
    </div>
  );
}

// ── ResultRow ─────────────────────────────────────────────────────────────
function ResultRow({ r }) {
  const [open, setOpen] = useState(false);
  const labelColor = r.ensemble_label === 1 ? T.ok : T.danger;

  return (
    <div style={{
      border: "0.5px solid var(--color-border-tertiary)",
      borderRadius: 8, marginBottom: 6, overflow: "hidden",
    }}>
      <div
        onClick={() => setOpen(!open)}
        style={{
          display: "flex", alignItems: "center", gap: 12, padding: "10px 14px",
          cursor: "pointer", background: "var(--color-background-primary)",
        }}
      >
        {r.ensemble_label === 1
          ? <CheckCircle size={16} color={T.ok} />
          : <XCircle size={16} color={T.danger} />}
        <span style={{ flex: 1, fontSize: 13, fontWeight: 500, color: "var(--color-text-primary)" }}>
          {r.question.length > 80 ? r.question.slice(0, 80) + "…" : r.question}
        </span>
        <JudgeScorePill score={r.ensemble_score} />
        {r.cross_lingual_flag && badge("cross-lingual", T.warn)}
        {r.primary_failure_mode !== "none" && badge(r.primary_failure_mode.replace(/_/g, " "), FAILURE_COLORS[r.primary_failure_mode] || T.muted)}
        {open ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
      </div>

      {open && (
        <div style={{ padding: "12px 14px", borderTop: "0.5px solid var(--color-border-tertiary)", fontSize: 13 }}>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <div>
              <div style={{ color: "var(--color-text-secondary)", marginBottom: 4 }}>Generated answer</div>
              <div style={{ color: "var(--color-text-primary)", lineHeight: 1.6 }}>{r.answer || "—"}</div>
            </div>
            <div>
              <div style={{ color: "var(--color-text-secondary)", marginBottom: 6 }}>Judge verdicts</div>
              {r.judge_scores?.map((j) => (
                <div key={j.judge} style={{ marginBottom: 8 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 4 }}>
                    <span style={{ fontWeight: 500, color: j.judge.includes("gemini") ? T.gemini : T.gpt }}>
                      {j.judge}
                    </span>
                    <JudgeScorePill score={j.faithfulness_score} />
                    {j.cross_lingual_flag && badge("⚠ cross-lingual", T.warn)}
                  </div>
                  <div style={{ color: "var(--color-text-secondary)", fontSize: 12, lineHeight: 1.5 }}>
                    {j.reasoning}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {r.retrieved_clauses?.length > 0 && (
            <div style={{ marginTop: 12 }}>
              <div style={{ color: "var(--color-text-secondary)", marginBottom: 6 }}>Retrieved clauses</div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                {r.retrieved_clauses.map((c, i) => (
                  <span key={i} style={{
                    fontSize: 11, padding: "3px 8px",
                    background: "var(--color-background-secondary)",
                    borderRadius: 6, color: "var(--color-text-secondary)",
                    border: "0.5px solid var(--color-border-tertiary)",
                  }}>
                    {c.act_name} §{c.section} ({c.language}) · {fmt2(c.score)}
                    {c.is_amended && " ⚠ amended"}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// ── LiveEval panel ────────────────────────────────────────────────────────
function LiveEval() {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer]     = useState("");
  const [loading, setLoading]   = useState(false);
  const [result, setResult]     = useState(null);
  const [error, setError]       = useState("");

  const run = async () => {
    if (!question.trim()) return;
    setLoading(true); setError(""); setResult(null);
    try {
      const res = await fetch(`${API}/api/eval/single`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          answer: answer.trim() || null,
          judge_models: ["gemini-2.5-flash", "gpt-4.1"],
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      setResult(await res.json());
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <div style={{ marginBottom: 12 }}>
        <label style={{ fontSize: 13, color: "var(--color-text-secondary)", display: "block", marginBottom: 6 }}>
          Legal question (Bangla or English)
        </label>
        <textarea
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          rows={3}
          placeholder="e.g. What is the punishment for murder under Bangladeshi law?"
          style={{ width: "100%", boxSizing: "border-box", resize: "vertical" }}
        />
      </div>
      <div style={{ marginBottom: 14 }}>
        <label style={{ fontSize: 13, color: "var(--color-text-secondary)", display: "block", marginBottom: 6 }}>
          Pre-generated answer (leave blank to call Qanun API live)
        </label>
        <textarea
          value={answer}
          onChange={(e) => setAnswer(e.target.value)}
          rows={3}
          placeholder="Paste the RAG-generated answer here, or leave blank..."
          style={{ width: "100%", boxSizing: "border-box", resize: "vertical" }}
        />
      </div>
      <button onClick={run} disabled={loading || !question.trim()} style={{ marginBottom: 16 }}>
        {loading ? <><RefreshCw size={14} style={{ marginRight: 6, display: "inline" }} />Evaluating…</> : <><Zap size={14} style={{ marginRight: 6, display: "inline" }} />Run evaluation ↗</>}
      </button>

      {error && (
        <div style={{ padding: 12, borderRadius: 8, background: T.danger + "18", color: T.danger, fontSize: 13, marginBottom: 12 }}>
          {error}
        </div>
      )}
      {result && <ResultRow r={result} />}
    </div>
  );
}

// ── Main dashboard ────────────────────────────────────────────────────────
export default function App() {
  const [tab, setTab] = useState("dashboard");
  const [batchResult, setBatchResult] = useState(null);
  const [loading, setLoading]         = useState(false);
  const [samples, setSamples]         = useState("");
  const [error, setError]             = useState("");

  const runBatch = useCallback(async () => {
    if (!samples.trim()) return;
    setLoading(true); setError(""); setBatchResult(null);
    try {
      let parsed;
      try { parsed = JSON.parse(samples); }
      catch { throw new Error("Invalid JSON in samples field"); }

      const res = await fetch(`${API}/api/eval/batch/sync`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          samples: parsed,
          judge_models: ["gemini-2.5-flash", "gpt-4.1"],
          use_qanun_api: true,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      setBatchResult(await res.json());
      setTab("dashboard");
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, [samples]);

  // Failure mode chart data
  const failureData = batchResult
    ? Object.entries(batchResult.failure_mode_distribution).map(([k, v]) => ({
        name: k.replace(/_/g, " ").replace("cross lingual grounding mismatch", "cross-lingual"),
        count: v,
        color: FAILURE_COLORS[k] || T.muted,
      }))
    : [];

  const radarData = batchResult
    ? [
        { metric: "Precision",   value: +(batchResult.precision * 100).toFixed(1) },
        { metric: "Recall",      value: +(batchResult.recall * 100).toFixed(1) },
        { metric: "F1",          value: +(batchResult.f1 * 100).toFixed(1) },
        { metric: "Faithfulness",value: +(batchResult.avg_faithfulness * 100).toFixed(1) },
        { metric: "Agreement",   value: +(batchResult.judge_agreement_avg * 100).toFixed(1) },
      ]
    : [];

  const Tab = ({ id, label, icon: Icon }) => (
    <button
      onClick={() => setTab(id)}
      style={{
        display: "flex", alignItems: "center", gap: 6, padding: "8px 14px",
        borderRadius: 8, border: "none", cursor: "pointer", fontSize: 13, fontWeight: 500,
        background: tab === id ? "var(--color-background-secondary)" : "transparent",
        color: tab === id ? "var(--color-text-primary)" : "var(--color-text-secondary)",
      }}
    >
      <Icon size={14} />{label}
    </button>
  );

  return (
    <div style={{ padding: "1.5rem 0", maxWidth: 820, margin: "0 auto" }}>
      <h2 style={{ sr: true }}>Legal RAG Faithfulness Evaluator Dashboard</h2>

      {/* Header */}
      <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 24 }}>
        <div style={{
          width: 38, height: 38, borderRadius: 10,
          background: T.gemini + "22", display: "flex", alignItems: "center", justifyContent: "center",
        }}>
          <Scale size={20} color={T.gemini} />
        </div>
        <div>
          <div style={{ fontWeight: 500, fontSize: 16 }}>Legal RAG Faithfulness Evaluator</div>
          <div style={{ fontSize: 12, color: "var(--color-text-secondary)" }}>
            Qanun · Gemini 2.5 Flash + GPT-4.1 · Qwen Embeddings · Qdrant
          </div>
        </div>
        {batchResult && badge(`${batchResult.evaluated} evaluated`, T.gemini)}
      </div>

      {/* Tabs */}
      <div style={{ display: "flex", gap: 4, marginBottom: 20 }}>
        <Tab id="dashboard" label="Dashboard" icon={Activity} />
        <Tab id="live"      label="Live Eval"  icon={Search} />
        <Tab id="batch"     label="Batch Eval" icon={FileText} />
        <Tab id="results"   label="Results"    icon={CheckCircle} />
      </div>

      {/* ── Dashboard tab ── */}
      {tab === "dashboard" && (
        <div>
          {!batchResult ? (
            <div style={{
              padding: 40, textAlign: "center", borderRadius: 12,
              border: "1px dashed var(--color-border-tertiary)",
              color: "var(--color-text-secondary)", fontSize: 14,
            }}>
              <Globe size={32} style={{ opacity: 0.3, marginBottom: 12 }} />
              <div>No evaluation run yet.</div>
              <div style={{ marginTop: 6, fontSize: 12 }}>
                Use <strong>Live Eval</strong> for a single Q&A or <strong>Batch Eval</strong> for the full 150-sample set.
              </div>
            </div>
          ) : (
            <>
              {/* Metric cards */}
              <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginBottom: 20 }}>
                <MetricCard label="Precision"       value={pct(batchResult.precision)}       accent={batchResult.precision > 0.7 ? T.ok : T.warn} />
                <MetricCard label="Recall"          value={pct(batchResult.recall)}          accent={batchResult.recall > 0.7 ? T.ok : T.warn} />
                <MetricCard label="F1"              value={pct(batchResult.f1)} />
                <MetricCard label="Avg Faithfulness" value={fmt2(batchResult.avg_faithfulness)} />
                <MetricCard label="Cross-lingual %" value={pct(batchResult.cross_lingual_rate)} accent={T.warn} />
                <MetricCard label="Judge Agreement" value={fmt2(batchResult.judge_agreement_avg)} />
              </div>

              {/* Charts row */}
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16, marginBottom: 20 }}>
                {/* Radar */}
                <div style={{
                  background: "var(--color-background-primary)",
                  border: "0.5px solid var(--color-border-tertiary)", borderRadius: 10, padding: 16,
                }}>
                  <div style={{ fontSize: 13, fontWeight: 500, marginBottom: 12 }}>Evaluation metrics</div>
                  <ResponsiveContainer width="100%" height={200}>
                    <RadarChart data={radarData}>
                      <PolarGrid stroke="var(--color-border-tertiary)" />
                      <PolarAngleAxis dataKey="metric" tick={{ fontSize: 11 }} />
                      <Radar dataKey="value" stroke={T.gemini} fill={T.gemini} fillOpacity={0.25} />
                    </RadarChart>
                  </ResponsiveContainer>
                </div>

                {/* Failure modes */}
                <div style={{
                  background: "var(--color-background-primary)",
                  border: "0.5px solid var(--color-border-tertiary)", borderRadius: 10, padding: 16,
                }}>
                  <div style={{ fontSize: 13, fontWeight: 500, marginBottom: 12 }}>Failure mode distribution</div>
                  <ResponsiveContainer width="100%" height={200}>
                    <BarChart data={failureData} layout="vertical" margin={{ left: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border-tertiary)" />
                      <XAxis type="number" tick={{ fontSize: 11 }} />
                      <YAxis type="category" dataKey="name" width={110} tick={{ fontSize: 10 }} />
                      <Tooltip />
                      <Bar dataKey="count" radius={[0, 4, 4, 0]}>
                        {failureData.map((entry, i) => (
                          <Cell key={i} fill={entry.color} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </>
          )}
        </div>
      )}

      {/* ── Live Eval tab ── */}
      {tab === "live" && (
        <div style={{
          background: "var(--color-background-primary)",
          border: "0.5px solid var(--color-border-tertiary)", borderRadius: 10, padding: 20,
        }}>
          <div style={{ fontSize: 14, fontWeight: 500, marginBottom: 16 }}>
            Single Q&A faithfulness evaluation
          </div>
          <LiveEval />
        </div>
      )}

      {/* ── Batch Eval tab ── */}
      {tab === "batch" && (
        <div style={{
          background: "var(--color-background-primary)",
          border: "0.5px solid var(--color-border-tertiary)", borderRadius: 10, padding: 20,
        }}>
          <div style={{ fontSize: 14, fontWeight: 500, marginBottom: 4 }}>Batch evaluation</div>
          <div style={{ fontSize: 12, color: "var(--color-text-secondary)", marginBottom: 16 }}>
            Paste a JSON array of annotated Q&A pairs (see <code>data/samples/annotated_qa.json</code> for schema).
          </div>
          <textarea
            value={samples}
            onChange={(e) => setSamples(e.target.value)}
            rows={10}
            placeholder={'[\n  {\n    "question": "...",\n    "answer": "...",\n    "gold_label": 1\n  }\n]'}
            style={{ width: "100%", boxSizing: "border-box", fontFamily: "monospace", fontSize: 12, resize: "vertical" }}
          />
          {error && (
            <div style={{ padding: 10, borderRadius: 8, background: T.danger + "18", color: T.danger, fontSize: 13, margin: "10px 0" }}>
              {error}
            </div>
          )}
          <div style={{ display: "flex", gap: 10, marginTop: 12 }}>
            <button onClick={runBatch} disabled={loading || !samples.trim()}>
              {loading
                ? <><RefreshCw size={14} style={{ marginRight: 6, display: "inline" }} />Running…</>
                : <><FileText size={14} style={{ marginRight: 6, display: "inline" }} />Run batch eval ↗</>}
            </button>
            <button
              onClick={() => setSamples(JSON.stringify([
                { id: "qa_001", question: "What is the burden of proof under Section 101 of the Evidence Act 1872?", answer: "Under Section 101, the burden of proof lies on the party asserting the affirmative.", gold_label: 1, source_language: "en", act_reference: "Evidence Act 1872, s.101" },
                { id: "qa_002", question: "বাংলাদেশের দণ্ডবিধির ৩০২ ধারায় হত্যার শাস্তি কী?", answer: "Under Section 302 of the Penal Code 1860, murder is punishable by death or life imprisonment.", gold_label: 1, source_language: "bn", act_reference: "Penal Code 1860, s.302" },
              ], null, 2))}
            >
              Load example samples
            </button>
          </div>
        </div>
      )}

      {/* ── Results tab ── */}
      {tab === "results" && (
        <div>
          {!batchResult ? (
            <div style={{ padding: 40, textAlign: "center", color: "var(--color-text-secondary)", fontSize: 14 }}>
              Run a batch evaluation first to see results here.
            </div>
          ) : (
            <>
              <div style={{ fontSize: 13, color: "var(--color-text-secondary)", marginBottom: 14 }}>
                {batchResult.results.length} results · click any row to expand
              </div>
              {batchResult.results.map((r) => (
                <ResultRow key={r.qa_id} r={r} />
              ))}
            </>
          )}
        </div>
      )}
    </div>
  );
}
