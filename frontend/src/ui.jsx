import React from "react";

export const percent = (value) => `${(100 * value).toFixed(1)}%`;
export const megabytes = (bytes) => `${(bytes / 1048576).toFixed(2)} MB`;
export const dateTime = (value) => new Date(value).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
export const TYPE_NAMES = { video: "Video", audio: "Audio", combined: "Video + audio" };

export function Notice({ kind = "error", children }) {
  return children ? <div className={`notice ${kind}`} role={kind === "error" ? "alert" : "status"}>{children}</div> : null;
}

export function Badge({ item }) {
  const label = item.prediction?.final_prediction;
  if (label) return <span className={`badge ${label.toLowerCase()}`}>{label}</span>;
  return <span className={`badge ${item.status}`}>{item.status}</span>;
}

export function Progress({ value, label }) {
  return (
    <div className="progress">
      <div className="progress-label"><span>{label}</span><span>{value}%</span></div>
      <div className="progress-track" role="progressbar" aria-label={label} aria-valuenow={value}
        aria-valuemin="0" aria-valuemax="100"><div style={{ width: `${value}%` }} /></div>
    </div>
  );
}

export function Panel({ title, note, action, children }) {
  return (
    <section className="panel">
      {title && <div className="panel-heading"><div><h2>{title}</h2>{note && <p className="muted">{note}</p>}</div>{action}</div>}
      {children}
    </section>
  );
}

export function AnalysisTable({ items, onDelete }) {
  return (
    <div className="table-wrap">
      <table>
        <thead><tr><th>File</th><th>Type</th><th>Date</th><th>Result</th><th>Confidence</th><th><span className="sr-only">Actions</span></th></tr></thead>
        <tbody>{items.map((item) => (
          <tr key={item.analysis_id}>
            <td className="file-cell"><a href={`#/analysis/${item.analysis_id}`}>{item.filename}</a>
              {item.audio_filename && <small>with {item.audio_filename}</small>}</td>
            <td>{TYPE_NAMES[item.media_type]}</td>
            <td>{dateTime(item.created_at)}</td>
            <td><Badge item={item} /></td>
            <td>{item.prediction ? percent(item.prediction.final_confidence) : "Not available"}</td>
            <td className="row-actions">
              <a className="button small" href={`#/analysis/${item.analysis_id}`}>Open</a>
              {onDelete && <button className="button small danger" onClick={() => onDelete(item)}
                disabled={["queued", "running"].includes(item.status)}>Delete</button>}
            </td>
          </tr>))}
        </tbody>
      </table>
    </div>
  );
}
