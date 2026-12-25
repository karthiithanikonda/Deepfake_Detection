import React, { useEffect, useState } from "react";
import { api, session } from "./api";
import { Notice } from "./ui";

export function Landing({ user }) {
  return (
    <div className="landing">
      <header className="public-bar"><Brand /><nav><a href="#/about">About</a>
        {user ? <a className="button primary" href="#/dashboard">Dashboard</a>
          : <><a href="#/login">Sign in</a><a className="button primary" href="#/register">Create account</a></>}
      </nav></header>
      <section className="hero">
        <h1>Check a video or a voice for signs of a deepfake</h1>
        <p>Upload a file. The face and the sound are scored separately, then combined. You see which frames and
          which part of the sound influenced the result, and you can download a report.</p>
        <a className="button primary large" href={user ? "#/upload/video" : "#/register"}>
          {user ? "Analyse a file" : "Create an account"}</a>
      </section>
      <section className="feature-grid">
        <article><h2>Video</h2><p>Finds faces, scores frames with three models and marks the most suspicious ones.</p></article>
        <article><h2>Audio</h2><p>Scores speech piece by piece and shows the spectrogram behind the result.</p></article>
        <article><h2>Video with audio</h2><p>Combines both scores. If one part is missing, the result says so.</p></article>
        <article><h2>PDF report</h2><p>Keeps the file details, scores, evidence and limitations in one document.</p></article>
      </section>
      <p className="disclaimer">Results are AI-generated assessments, not definitive proof of manipulation.</p>
    </div>
  );
}

export function Brand() {
  return <a className="brand" href="#/"><span className="brand-mark">D</span><span><strong>DeepGuard</strong>
    <small>Deepfake detection</small></span></a>;
}

export function AuthPage({ mode, onSignedIn }) {
  const creating = mode === "register";
  const [form, setForm] = useState({ username: "", email: "", login: "", password: "" });
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => setError(""), [mode]);
  const field = (name) => ({ value: form[name], onChange: (e) => setForm({ ...form, [name]: e.target.value }), required: true });

  async function submit(event) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const { username, email, login, password } = form;
      const answer = creating ? await api.register({ username, email, password }) : await api.login({ login, password });
      session.save(answer.access_token);
      onSignedIn(answer.user);
    } catch (problem) {
      setError(problem.message);
      setBusy(false);
    }
  }

  return (
    <div className="auth-page">
      <Brand />
      <form className="panel auth-card" onSubmit={submit}>
        <h1>{creating ? "Create an account" : "Sign in"}</h1>
        {creating ? <>
          <label>Username<input {...field("username")} minLength="3" maxLength="40" pattern="[A-Za-z0-9_.\-]+"
            title="Letters, numbers, dot, dash and underscore" autoComplete="username" /></label>
          <label>Email<input {...field("email")} type="email" autoComplete="email" /></label>
        </> : <label>Username or email<input {...field("login")} autoComplete="username" /></label>}
        <label>Password<input {...field("password")} type="password" minLength={creating ? 8 : undefined}
          autoComplete={creating ? "new-password" : "current-password"} />
          {creating && <small className="muted">At least 8 characters</small>}</label>
        <Notice>{error}</Notice>
        <button className="button primary" disabled={busy}>{busy ? "Please wait" : creating ? "Create account" : "Sign in"}</button>
        <p className="muted">{creating ? <>Already registered? <a href="#/login">Sign in</a></>
          : <>New here? <a href="#/register">Create an account</a></>}</p>
      </form>
    </div>
  );
}
