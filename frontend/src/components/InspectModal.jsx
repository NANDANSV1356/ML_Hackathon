import React from "react";
import { ArrowRight, Check, X } from "lucide-react";

export default function InspectModal({
  row,
  onClose,
  onOpenInLab,
  reviewed = false,
  onToggleReview,
}) {
  if (!row) return null;
  const actual = row.actual_appliances_wh ?? row.actual_wh;
  const high = row.anomaly_type === "high_spike";
  const low = row.anomaly_type === "low_drop";
  return (
    <div className="back" onClick={onClose}>
      <article
        className="panel modal ml-modal"
        role="dialog"
        aria-label="Reading details"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="row" style={{ margin: 0 }}>
          <div>
            <h2>{row.timestamp}</h2>
            <small>{row.cluster_name || "Daily habit"}</small>
          </div>
          <button className="circle" onClick={onClose} aria-label="Close">
            <X size={18} />
          </button>
        </div>

        <div className="ml-kpis mini">
          <div className="ml-mini">
            <span>Actual</span>
            <b>{actual ?? "—"} Wh</b>
          </div>
          <div className="ml-mini">
            <span>Predicted</span>
            <b className="accent">{row.predicted_wh} Wh</b>
          </div>
          <div className="ml-mini">
            <span>Diff</span>
            <b>
              {row.residual_wh !== null && row.residual_wh !== undefined
                ? `${row.residual_wh > 0 ? "+" : ""}${row.residual_wh}`
                : "—"}
            </b>
          </div>
        </div>

        <div className="ml-pills compact">
          <span className={"ml-chip " + (high ? "red" : low ? "blue" : "mint")}>
            {high ? "↑ High jump" : low ? "↓ Low drop" : "Normal"}
          </span>
          {reviewed && <span className="ml-chip mint">Reviewed</span>}
          {row.tou_label && <span className="ml-chip">{row.tou_label}</span>}
        </div>

        <p className="ml-muted">
          {high
            ? "Much higher than expected. Check whether a heater, dryer, or kettle overlapped in this 10-minute slot."
            : low
              ? "Much lower than recent readings. Check if an appliance finished early or a reading dipped."
              : "Close to the predicted value."}
        </p>

        <div className="ml-pills">
          <button
            className="ml-btn"
            onClick={() => {
              onClose();
              onOpenInLab(row);
            }}
          >
            Test in Check Reading <ArrowRight size={14} />
          </button>
          <button
            className="ml-btn primary"
            onClick={() => {
              onToggleReview(row.timestamp);
              onClose();
            }}
          >
            <Check size={14} /> {reviewed ? "Reopen" : "Mark reviewed"}
          </button>
        </div>
      </article>
    </div>
  );
}
