import React, { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import { AnalysisTable, megabytes, Notice, Panel, Progress } from "./ui";

const VIDEO_TYPES = [".mp4", ".mov", ".avi", ".mkv", ".webm"];
const AUDIO_TYPES = [".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"];
const LIMITS = { video: 500, audio: 100 };

const Empty = () => <div className="empty"><p>No analyses yet.</p><a className="button primary" href="#/upload/video">Analyse a file</a></div>;

export function Dashboard({ user }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => {
    Promise.all([api.stats(), api.history(5, 0), api.health(), api.models()])
      .then(([stats, recent, health, models]) => setData({ stats, recent, health, models }))
      .catch((problem) => setError(problem.message));
  }, []);
  if (!data) return <><h1>Dashboard</h1>{error ? <Notice>{error}</Notice> : <p className="muted">Loading</p>}</>;
  const { stats, recent, health, models } = data;
  const missing = models.models.filter((m) => !m.available);
  return (
    <>
      <h1>Hello, {user.username}</h1>
      <div className="stats-grid">
        {[["Analyses", stats.total], ["Called fake", stats.fake], ["Called real", stats.real], ["Failed", stats.failed]]
          .map(([name, value]) => <div className="stat" key={name}><span>{name}</span><strong>{value}</strong></div>)}
      </div>
      <div className="choice-grid">
        <a href="#/upload/video"><strong>Video</strong><span>Face and the sound inside the video</span></a>
        <a href="#/upload/audio"><strong>Audio</strong><span>A voice recording or music file with speech</span></a>
        <a href="#/upload/combined"><strong>Video + separate audio</strong><span>Two files, scored together</span></a>
      </div>
      <Panel title="Recent analyses" action={recent.total > 0 && <a href="#/history">See all {recent.total}</a>}>
        {recent.items.length ? <AnalysisTable items={recent.items} /> : <Empty />}
      </Panel>
      <Panel title="System">
        <dl className="facts">
          <div><dt>Database</dt><dd>{health.database.engine === "postgresql" ? "PostgreSQL" : "SQLite (local fallback)"}
            {health.database.connected ? ", connected" : ", not connected"}</dd></div>
          <div><dt>Models</dt><dd>{missing.length ? `Missing: ${missing.map((m) => m.name).join(", ")}` : `All ${models.models.length} model files found`}</dd></div>
          <div><dt>FFmpeg</dt><dd>{health.ffmpeg ? "Found" : "Not found"}</dd></div>
          <div><dt>Runs on</dt><dd>{models.device.toUpperCase()}</dd></div>
        </dl>
      </Panel>
    </>
  );
}

function FilePicker({ kind, file, onPick, disabled }) {
  const [over, setOver] = useState(false);
  const [error, setError] = useState("");
  const types = kind === "video" ? VIDEO_TYPES : AUDIO_TYPES;

  function pick(chosen) {
    if (!chosen) return;
    const extension = chosen.name.slice(chosen.name.lastIndexOf(".")).toLowerCase();
    let problem = "";
    if (!types.includes(extension)) problem = `This file type is not supported. Use ${types.join(", ")}.`;
    else if (chosen.size === 0) problem = "This file is empty.";
    else if (chosen.size > LIMITS[kind] * 1048576) problem = `This file is larger than ${LIMITS[kind]} MB.`;
    setError(problem);
    onPick(problem ? null : chosen);
  }

  return (
    <div>
      <label className={`drop-zone ${over ? "over" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); if (!disabled) pick(e.dataTransfer.files[0]); }}>
        <input type="file" accept={types.join(",")} disabled={disabled}
          onChange={(e) => { pick(e.target.files[0]); e.target.value = ""; }} />
        <strong>{file ? file.name : `Choose ${kind === "video" ? "a video" : "an audio"} file or drop it here`}</strong>
        <span className="muted">{file ? `${megabytes(file.size)}. Click to choose another file.`
          : `${types.map((t) => t.slice(1).toUpperCase()).join(", ")}, up to ${LIMITS[kind]} MB`}</span>
      </label>
      <Notice>{error}</Notice>
    </div>
  );
}

const UPLOADS = {
  video: { title: "Analyse a video", note: "The face and the sound inside the video are both checked.", kinds: ["video"] },
  audio: { title: "Analyse audio", note: "Only the sound is checked. Clear speech works best.", kinds: ["audio"] },
  combined: { title: "Analyse a video with separate audio", note: "The audio file is used instead of the sound inside the video.", kinds: ["video", "audio"] },
};

export function Upload({ kind }) {
  const { title, note, kinds } = UPLOADS[kind];
  const [files, setFiles] = useState({});
  const [sent, setSent] = useState(null);
  const [error, setError] = useState("");

  async function submit(event) {
    event.preventDefault();
    setError("");
    setSent(0);
    try {
      const item = await api.upload(kind, files, setSent);
      window.location.hash = `#/analysis/${item.analysis_id}`;
    } catch (problem) {
      setError(problem.message);
      setSent(null);
    }
  }

  return (
    <>
      <h1>{title}</h1>
      <p className="muted lead">{note}</p>
      <nav className="tabs" aria-label="Upload type">{Object.entries({ video: "Video", audio: "Audio", combined: "Video + audio" })
        .map(([key, name]) => <a key={key} href={`#/upload/${key}`} aria-current={key === kind ? "page" : undefined}>{name}</a>)}</nav>
      <form className="panel" onSubmit={submit}>
        <div className={kinds.length > 1 ? "two-columns" : ""}>
          {kinds.map((name) => <FilePicker key={name} kind={name} file={files[name]} disabled={sent !== null}
            onPick={(file) => setFiles((old) => ({ ...old, [name]: file }))} />)}
        </div>
        {sent !== null && <Progress value={sent} label={sent < 100 ? "Uploading" : "Checking the file"} />}
        <Notice>{error}</Notice>
        <button className="button primary large" disabled={sent !== null || kinds.some((name) => !files[name])}>Start analysis</button>
        <p className="muted">Your file is deleted from the server after the analysis. Only the result is kept.</p>
      </form>
    </>
  );
}

const PAGE = 20;

export function History() {
  const [data, setData] = useState(null);
  const [offset, setOffset] = useState(0);
  const [error, setError] = useState("");
  const [removing, setRemoving] = useState(null);
  const load = useCallback(() => api.history(PAGE, offset).then(setData).catch((p) => setError(p.message)), [offset]);
  useEffect(() => { load(); }, [load]);

  async function remove() {
    try {
      await api.remove(removing.analysis_id);
      setError("");
      if (data.items.length === 1 && offset) setOffset(offset - PAGE);
      else await load();
    } catch (problem) {
      setError(problem.message);
    }
    setRemoving(null);
  }

  return (
    <>
      <h1>History</h1>
      <Notice>{error}</Notice>
      {removing && <div className="notice confirm" role="alertdialog" aria-label="Confirm delete">
        <span>Delete the result and report for {removing.filename}? This cannot be undone.</span>
        <span><button className="button small danger" autoFocus onClick={remove}>Delete</button>
          <button className="button small" onClick={() => setRemoving(null)}>Keep</button></span></div>}
      <Panel>
        {!data ? !error && <p className="muted">Loading</p>
          : data.items.length ? <AnalysisTable items={data.items} onDelete={setRemoving} /> : <Empty />}
        {data?.total > PAGE && <div className="pager">
          <button className="button small" disabled={offset === 0} onClick={() => setOffset(offset - PAGE)}>Newer</button>
          <span className="muted">{offset + 1} to {Math.min(offset + PAGE, data.total)} of {data.total}</span>
          <button className="button small" disabled={offset + PAGE >= data.total} onClick={() => setOffset(offset + PAGE)}>Older</button>
        </div>}
      </Panel>
    </>
  );
}
