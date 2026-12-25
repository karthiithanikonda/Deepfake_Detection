const TOKEN_KEY = "deepguard_token";
let onSignedOut = () => {};

export const session = {
  get token() { return localStorage.getItem(TOKEN_KEY); },
  save(token) { localStorage.setItem(TOKEN_KEY, token); },
  clear() { localStorage.removeItem(TOKEN_KEY); },
  whenSignedOut(callback) { onSignedOut = callback; },
};

function errorText(data, status) {
  if (Array.isArray(data?.detail)) {
    return data.detail.map((d) => `${d.loc?.at(-1) ?? "Field"}: ${d.msg}`).join(". ");
  }
  return data?.detail || `The server answered with error ${status}.`;
}

function authHeaders() {
  return session.token ? { Authorization: `Bearer ${session.token}` } : {};
}

async function request(path, { method = "GET", body, raw = false } = {}) {
  let response;
  try {
    response = await fetch(path, {
      method,
      headers: { ...authHeaders(), ...(body ? { "Content-Type": "application/json" } : {}) },
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new Error("The server cannot be reached. Check that the backend is running.");
  }
  if (response.status === 401 && session.token) {
    session.clear();
    onSignedOut();
  }
  if (!response.ok) throw new Error(errorText(await response.json().catch(() => null), response.status));
  if (raw) return response.blob();
  return response.status === 204 ? null : response.json();
}

// fetch() cannot report upload progress, so uploads use XMLHttpRequest.
function upload(kind, files, onProgress) {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    Object.entries(files).forEach(([name, file]) => file && form.append(name, file));
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/analyses/${kind}`);
    Object.entries(authHeaders()).forEach(([name, value]) => xhr.setRequestHeader(name, value));
    xhr.responseType = "json";
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(Math.round((100 * e.loaded) / e.total));
    xhr.onload = () => {
      if (xhr.status === 202) return resolve(xhr.response);
      if (xhr.status === 401) {
        session.clear();
        onSignedOut();
      }
      return reject(new Error(errorText(xhr.response, xhr.status)));
    };
    xhr.onerror = () => reject(new Error("The upload was interrupted. Check that the backend is running."));
    xhr.send(form);
  });
}

export const api = {
  health: () => request("/api/health"),
  models: () => request("/api/model-status"),
  register: (body) => request("/api/auth/register", { method: "POST", body }),
  login: (body) => request("/api/auth/login", { method: "POST", body }),
  me: () => request("/api/auth/me"),
  stats: () => request("/api/stats"),
  history: (limit, offset) => request(`/api/analyses?limit=${limit}&offset=${offset}`),
  analysis: (id) => request(`/api/analyses/${encodeURIComponent(id)}`),
  remove: (id) => request(`/api/analyses/${encodeURIComponent(id)}`, { method: "DELETE" }),
  report: (id) => request(`/api/analyses/${encodeURIComponent(id)}/report`, { raw: true }),
  upload,
};
