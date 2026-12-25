import React, { useEffect, useState } from "react";
import { api } from "./api";
import { dateTime, megabytes, Notice, Panel, percent, Progress, TYPE_NAMES } from "./ui";

const MODEL_NAMES = {
  video_net: "VideoDeepfakeNet", image_net: "MobileNetV3 frames", xception_video: "Xception video (for compressed videos)",
  audio_net: "AudioNet", xception_audio: "Xception audio (original)",
};

function ReportButton({ id }) {
  const [state, setState] = useState({ busy: false, error: "" });
  async function download() {
    setState({ busy: true, error: "" });
    try {
      const url = URL.createObjectURL(await api.report(id));
      const link = Object.assign(document.createElement("a"), { href: url, download: `deepfake-report-${id.slice(0, 8)}.pdf` });
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
      setState({ busy: false, error: "" });
    } catch (problem) {
      setState({ busy: false, error: problem.message });
    }
  }
  return <div><button className="button primary" onClick={download} disabled={state.busy}>
    {state.busy ? "Preparing the PDF" : "Download PDF report"}</button><Notice>{state.error}</Notice></div>;
}

function Part({ title, part }) {
  if (part.status !== "analysed") {
    return <Panel title={title}><p><strong>Not scored</strong></p><p className="muted">{part.reason}</p></Panel>;
  }
  return (
    <Panel title={title}>
      <p className={`part-label ${part.prediction.toLowerCase()}`}>{part.prediction} <span>{percent(part.confidence)} confidence</span></p>
      <Meter value={part.fake_probability} label="Probability of fake" />
      <details><summary>Scores of each model</summary>
        <p className="muted">Raw scores for fake, before calibration. They can disagree with the result above.</p>
        {Object.entries(part.model_scores).map(([key, value]) => <Meter key={key} value={value} label={MODEL_NAMES[key]} />)}
      </details>
    </Panel>
  );
}

function Meter({ value, label }) {
  return <div className="meter"><div><span>{label}</span><span>{percent(value)}</span></div>
    <div className="meter-track"><i style={{ width: percent(value) }} /></div></div>;
}

function Evidence({ result }) {
  const { video, audio } = result;
  return (
    <>
      {video.frames && <Panel title="Most suspicious frames" note="Left: the frame and the face that was found. Right: the areas that raised the fake score most, in warm colours.">
        <div className="frame-grid">{video.frames.slice(0, 4).map((f) => (
          <figure key={f.frame_index}>
            <div><img src={f.face_box_data_url} alt={`Frame at ${f.timestamp_sec} seconds`} /><img src={f.gradcam_data_url} alt="Heatmap of the face" /></div>
            <figcaption>{f.timestamp_sec.toFixed(2)} s, frame score {percent(f.fake_probability)}</figcaption>
          </figure>))}</div>
        <p className="muted">A face was found in {video.frames_with_face} of {video.frames_sampled} frames that were checked.</p>
      </Panel>}
      {audio.spectrogram_data_url && <Panel title="Sound" note="Time runs left to right. Low frequencies are at the bottom.">
        <div className="two-columns">
          <figure><img src={audio.spectrogram_data_url} alt="Spectrogram of the sound" /><figcaption>Spectrogram</figcaption></figure>
          <figure><img src={audio.gradcam_data_url} alt="Spectrogram with heatmap" /><figcaption>Areas that raised the fake score most</figcaption></figure>
        </div>
        {audio.segments.length > 1 && <div className="segments">{audio.segments.map((s) => <Meter key={s.start_sec}
          value={s.fake_probability} label={`${s.start_sec.toFixed(1)} to ${(s.start_sec + s.duration_sec).toFixed(1)} s`} />)}</div>}
      </Panel>}
    </>
  );
}

export function AnalysisPage({ id, report }) {
  const [item, setItem] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => {
    let timer;
    let stopped = false;
    setItem(null);
    setError("");
    async function load() {
      let again = true;
      try {
        const next = await api.analysis(id);
        if (stopped) return;
        setItem(next);
        setError("");
        again = ["queued", "running"].includes(next.status);
      } catch (problem) {
        if (stopped) return;
        setError(problem.message);
        again = !/not found|sign in/i.test(problem.message);
      }
      if (again) timer = setTimeout(load, 1500);
    }
    load();
    return () => { stopped = true; clearTimeout(timer); };
  }, [id]);

  if (!item) return <><h1>Analysis</h1>{error ? <Notice>{error}</Notice> : <p className="muted">Loading</p>}</>;
  const { result } = item;
  const name = item.filename + (item.audio_filename ? ` with ${item.audio_filename}` : "");

  if (["queued", "running"].includes(item.status)) {
    return <><h1>Analysis in progress</h1><Panel title={name}><Notice>{error}</Notice><Progress value={item.progress} label={item.stage} />
      <p className="muted">You can leave this page. The result will be in your history.</p></Panel></>;
  }
  if (item.status === "failed" || !result) {
    return <><h1>Analysis stopped</h1><Panel title={name}><Notice>{item.error || "The saved result file is missing."}</Notice>
      <a className="button primary" href={`#/upload/${item.media_type}`}>Try another file</a></Panel></>;
  }

  const facts = [["File", name], ["Type", TYPE_NAMES[item.media_type]], ["Size", megabytes(item.size_bytes)],
    ["Duration", `${item.duration_seconds.toFixed(2)} s`], ["Date", dateTime(item.created_at)],
    ["Processing time", `${result.processing_seconds} s on ${result.device.toUpperCase()}`], ["Analysis ID", item.analysis_id],
    ["SHA-256", item.sha256]];
  return (
    <>
      <div className="page-heading"><h1>{report ? "Forensic report" : "Result"}</h1>
        <div className="actions">
          {report ? <a className="button" href={`#/analysis/${id}`}>Back to result</a> : <a className="button" href={`#/report/${id}`}>View report</a>}
          <ReportButton id={id} /></div></div>
      <section className={`verdict ${result.prediction.toLowerCase()}`}>
        <div><span>Final result</span><strong>{result.prediction}</strong></div>
        <div><span>Confidence</span><strong>{percent(result.confidence)}</strong><small>{result.strength}</small></div>
        <p>{result.explanation}</p>
      </section>
      {result.warning && <Notice kind="warning">{result.warning}</Notice>}
      <p className="disclaimer">{result.disclaimer}</p>
      {report && <Panel title="File"><dl className="facts">{facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl></Panel>}
      <div className="two-columns"><Part title="Video" part={result.video} /><Part title="Audio" part={result.audio} /></div>
      <Evidence result={result} />
      {!report && <Panel title="File"><dl className="facts">{facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl></Panel>}
      <Panel title="How to read this">
        <p>{result.mode === "multimodal" ? "Video and audio were combined." : "Only one part could be scored, so nothing was combined."} Fusion: {result.fusion_method}.</p>
        <ul>{result.limitations.map((text) => <li key={text}>{text}</li>)}</ul>
      </Panel>
    </>
  );
}
