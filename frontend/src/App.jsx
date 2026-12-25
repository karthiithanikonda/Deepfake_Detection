import React, { useEffect, useState } from "react";
import { api, session } from "./api";
import { About } from "./About";
import { AuthPage, Brand, Landing } from "./Public";
import { AnalysisPage } from "./Result";
import { Notice } from "./ui";
import { Dashboard, History, Upload } from "./Workspace";

const readRoute = () => window.location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);
const go = (path) => { window.location.hash = `#/${path}`; };
const LINKS = [["dashboard", "Dashboard"], ["upload/video", "New analysis"], ["history", "History"], ["about", "About"]];

export default function App() {
  const [route, setRoute] = useState(readRoute);
  const [user, setUser] = useState(null);
  const [checking, setChecking] = useState(Boolean(session.token));
  const [error, setError] = useState("");

  useEffect(() => {
    const changed = () => { setRoute(readRoute()); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", changed);
    session.whenSignedOut(() => { setUser(null); go("login"); });
    if (session.token) api.me().then(setUser).catch((p) => setError(p.message)).finally(() => setChecking(false));
    return () => window.removeEventListener("hashchange", changed);
  }, []);

  const [page = "", part] = route;
  const isPublic = ["", "login", "register", "about"].includes(page);
  useEffect(() => {
    if (checking || error) return;
    if (!user && !isPublic) go("login");
    if (user && ["login", "register"].includes(page)) go("dashboard");
  }, [checking, error, user, isPublic, page]);

  if (checking) return <p className="loading">Loading</p>;
  if (error && !user && session.token) {
    return <div className="auth-page"><Brand /><Notice>{error}</Notice><button className="button" onClick={() => window.location.reload()}>Try again</button></div>;
  }
  if (page === "") return <Landing user={user} />;
  if (!user) {
    if (page === "about") return <div className="landing"><header className="public-bar"><Brand /><nav><a href="#/login">Sign in</a></nav></header><About /></div>;
    return isPublic ? <AuthPage mode={page} onSignedIn={(next) => { setUser(next); go("dashboard"); }} /> : null;
  }

  const pages = {
    dashboard: () => <Dashboard user={user} />,
    upload: () => ["video", "audio", "combined"].includes(part) && <Upload key={part} kind={part} />,
    history: () => <History />,
    analysis: () => part && <AnalysisPage id={part} />,
    report: () => part && <AnalysisPage id={part} report />,
    about: () => <About />,
  };
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <Brand />
        <nav aria-label="Main">{LINKS.map(([path, name]) => <a key={path} href={`#/${path}`}
          aria-current={path.split("/")[0] === page ? "page" : undefined}>{name}</a>)}</nav>
        <div className="account"><span>{user.username}</span>
          <button className="button small" onClick={() => { session.clear(); setUser(null); go("login"); }}>Sign out</button></div>
      </aside>
      <main>{pages[page]?.() || <><h1>Page not found</h1><a className="button" href="#/dashboard">Go to the dashboard</a></>}</main>
    </div>
  );
}
