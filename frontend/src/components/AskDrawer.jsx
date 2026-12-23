import React, { useEffect, useRef, useState } from "react";
import { Check, Send, Sparkles, X } from "lucide-react";
import { askAssistant } from "../api.js";

const STARTERS = [
  "Switch to Solar Sim and turn on EV",
  "Run the 12 test rows",
  "What if I cut 7 PM power by 30%?",
  "Test an evening jump",
  "How does this AI agent work?",
];

function renderLines(text) {
  return String(text)
    .split("\n")
    .filter((l) => l.trim() !== "")
    .map((line, i) => {
      const clean = line.replace(/^[-*]\s+/, "").trim();
      const bullet = /^[-*]\s+/.test(line.trim());
      const parts = clean.split(/(\*\*[^*]+\*\*)/g).map((seg, j) =>
        seg.startsWith("**") && seg.endsWith("**") ? (
          <strong key={j}>{seg.slice(2, -2)}</strong>
        ) : (
          <React.Fragment key={j}>{seg}</React.Fragment>
        ),
      );
      return bullet ? (
        <li key={i} className="ml-li">
          {parts}
        </li>
      ) : (
        <p key={i}>{parts}</p>
      );
    });
}

export default function AskDrawer({
  open,
  onClose,
  days,
  tariff,
  useTou,
  onRunActions,
}) {
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      text: "Hi! Ask anything about your energy data or tell me what to run — I can test a reading, run the 12 May rows, simulate savings, switch views, or change days and pricing right here.",
      actions: [],
    },
  ]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  const send = async (raw) => {
    const q = (raw ?? input).trim();
    if (!q || busy) return;
    setInput("");
    const history = messages.slice(-6).map((m) => ({ role: m.role, text: m.text }));
    setMessages((m) => [...m, { role: "user", text: q }]);
    setBusy(true);
    try {
      const res = await askAssistant({
        question: q,
        days,
        tariff,
        useTou,
        history,
      });
      const actions = Array.isArray(res.actions) ? res.actions : [];
      if (actions.length > 0) await onRunActions?.(actions);
      setMessages((m) => [...m, { role: "assistant", text: res.answer, actions }]);
    } catch (err) {
      setMessages((m) => [
        ...m,
        {
          role: "assistant",
          text: `Sorry, I couldn't run that right now: ${err.message}`,
          actions: [],
        },
      ]);
    } finally {
      setBusy(false);
    }
  };

  if (!open) return null;
  return (
    <div className="ask-back" onClick={onClose}>
      <aside
        className="ask-drawer"
        aria-label="Ask AI Agent"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="row ask-head">
          <div className="row">
            <span className="icon green">
              <Sparkles size={18} />
            </span>
            <div>
              <h2>Ask AI Agent</h2>
              <small>Gemini tool-calling → live FastAPI</small>
            </div>
          </div>
          <button className="circle" onClick={onClose} aria-label="Close Ask AI">
            <X size={18} />
          </button>
        </div>

        <div className="ask-msgs">
          {messages.map((m, i) => (
            <div key={i} className={"ask-msg " + m.role}>
              {Array.isArray(m.actions) && m.actions.length > 0 && (
                <div className="ask-acts">
                  {m.actions.map((a, j) => (
                    <span className="ml-chip mint" key={j}>
                      <Check size={11} /> {a.label}
                    </span>
                  ))}
                </div>
              )}
              {renderLines(m.text)}
            </div>
          ))}
          {busy && <div className="ask-msg assistant muted">Running…</div>}
          <div ref={endRef} />
        </div>

        <div className="ask-foot">
          <div className="ml-pills compact">
            {STARTERS.map((s) => (
              <button
                key={s}
                className="ml-pill"
                disabled={busy}
                onClick={() => send(s)}
              >
                {s}
              </button>
            ))}
          </div>
          <form
            className="ask-form"
            onSubmit={(e) => {
              e.preventDefault();
              send();
            }}
          >
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask or tell me what to run…"
            />
            <button
              type="submit"
              className="circle play"
              disabled={busy || !input.trim()}
              aria-label="Send command"
            >
              <Send size={16} />
            </button>
          </form>
        </div>
      </aside>
    </div>
  );
}
