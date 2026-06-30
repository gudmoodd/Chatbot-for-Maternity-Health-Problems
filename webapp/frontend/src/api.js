const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

export function getToken() {
  return localStorage.getItem("mbc_token");
}

export function setToken(token) {
  localStorage.setItem("mbc_token", token);
}

export function clearToken() {
  localStorage.removeItem("mbc_token");
}

async function request(path, options = {}) {
  const token = getToken();

  const headers = {
    "Content-Type": "application/json",
    ...(options.headers || {})
  };

  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers
  });

  const data = await res.json().catch(() => ({}));

  if (!res.ok) {
    throw new Error(data.detail || "Request failed.");
  }

  return data;
}

export const api = {
  login(email, password) {
    return request("/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password })
    });
  },

  listSessions() {
    return request("/sessions");
  },

  createSession(title = "Cuộc trò chuyện mới") {
    return request("/sessions", {
      method: "POST",
      body: JSON.stringify({ title })
    });
  },

  getMessages(sessionId) {
    return request(`/sessions/${sessionId}/messages`);
  },

  sendMessage(session_id, message) {
    return request("/chat", {
      method: "POST",
      body: JSON.stringify({ session_id, message })
    });
  }
};
