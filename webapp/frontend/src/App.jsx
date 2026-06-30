import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Baby,
  Bot,
  HeartPulse,
  LogOut,
  MessageCirclePlus,
  Search,
  Send,
  ShieldCheck,
  Sparkles,
  UserRound
} from "lucide-react";
import { api, clearToken, getToken, setToken } from "./api";

function Login({ onLogin }) {
  const [email, setEmail] = useState("demo@local");
  const [password, setPassword] = useState("demo123");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function submit(e) {
    e.preventDefault();
    setError("");
    setLoading(true);

    try {
      const data = await api.login(email, password);
      setToken(data.access_token);
      onLogin(data.user);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="loginPage">
      <div className="loginCard">
        <div className="logoBig">
          <Baby size={34} />
        </div>
        <h1>Mẹ Bầu Care</h1>
        <p className="muted">
          Chatbot thai sản tiếng Việt chạy local bằng Qwen2.5 7B + LoRA adapter + RAG.
        </p>

        <form onSubmit={submit} className="loginForm">
          <label>Email</label>
          <input value={email} onChange={(e) => setEmail(e.target.value)} />

          <label>Password</label>
          <input
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
          />

          {error && <div className="errorBox">{error}</div>}

          <button className="primaryBtn" disabled={loading}>
            {loading ? "Đang đăng nhập..." : "Đăng nhập demo"}
          </button>
        </form>

        <p className="hint">Demo: demo@local / demo123</p>
      </div>
    </div>
  );
}

function renderMarkdown(text) {
  let s = (text || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");

  s = s
    .replace(/^### (.*)$/gm, "<h3>$1</h3>")
    .replace(/^## (.*)$/gm, "<h2>$1</h2>")
    .replace(/^# (.*)$/gm, "<h1>$1</h1>")
    .replace(/^\- (.*)$/gm, "<li>$1</li>")
    .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
    .replace(/\n/g, "<br/>");

  return s;
}

function Markdown({ text }) {
  const html = useMemo(() => renderMarkdown(text), [text]);
  return <div className="markdown" dangerouslySetInnerHTML={{ __html: html }} />;
}

function shortText(text, max = 72) {
  const value = String(text || "").replace(/\s+/g, " ").trim();
  return value.length > max ? value.slice(0, max).trim() + "..." : value;
}

function formatSourceName(source) {
  const raw = String(source || "").trim();
  const key = raw.toLowerCase();

  const names = {
    cdc: "CDC",
    nhs: "NHS",
    fda: "FDA",
    tudu: "Bệnh viện Từ Dũ",
    phuongchaucantho_san_khoa: "BV Phương Châu",
    phusantrunguong_giai_dap_y_hoc: "BV Phụ sản TW",
    yhoccongdong: "Y học cộng đồng",
    hellobacsi_mang_thai: "Hello Bacsi",
    marrybaby_mang_thai: "MarryBaby",
    manual_curated_authoritative: "Nguồn y khoa",
  };

  return names[key] || raw.replaceAll("_", " ") || "Nguồn RAG";
}

function compactSources(sources) {
  const seen = new Set();
  const items = [];

  for (const source of sources || []) {
    const sourceName = formatSourceName(source.source_name || source.source);
    const title = shortText(source.title || "", 70);
    const key = `${sourceName}|${title || source.chunk_id || ""}`;

    if (seen.has(key)) continue;
    seen.add(key);

    items.push({
      sourceName,
      title,
      chunkId: source.chunk_id,
    });
  }

  return items.slice(0, 3);
}

function Message({ message }) {
  const isUser = message.role === "user";
  const meta = message.metadata_json || {};
  const sources = meta.rag_sources || [];
  const redFlags = meta.safety?.red_flags || [];
  const compact = compactSources(sources);
  const sourceNames = [...new Set(compact.map((s) => s.sourceName))];

  return (
    <div className={`messageRow ${isUser ? "right" : "left"}`}>
      <div className={`avatar ${isUser ? "userAvatar" : "botAvatar"}`}>
        {isUser ? <UserRound size={18} /> : <Bot size={18} />}
      </div>

      <div className={`bubble ${isUser ? "userBubble" : "botBubble"}`}>
        <Markdown text={message.content} />

        {!isUser && redFlags.length > 0 && (
          <div className="warningStrip">
            <HeartPulse size={15} />
            Dấu hiệu cần lưu ý: {redFlags.join(", ")}
          </div>
        )}

        {!isUser && compact.length > 0 && (
          <details className="sourceBox compactSourceBox">
            <summary className="sourceTitle">
              <Search size={14} />
              Nguồn tham khảo: {sourceNames.join(", ")}
            </summary>
            <div className="sourcePills">
              {compact.map((s, idx) => (
                <span key={idx} title={s.title || s.chunkId}>
                  {s.sourceName}{s.title ? ` · ${s.title}` : ""}
                </span>
              ))}
            </div>
          </details>
        )}
      </div>
    </div>
  );
}

function Sidebar({ sessions, selected, onSelect, onNew, onLogout }) {
  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="logoSmall">
          <Baby size={22} />
        </div>
        <div>
          <b>Mẹ Bầu Care</b>
          <span>Qwen + RAG</span>
        </div>
      </div>

      <button className="newBtn" onClick={onNew}>
        <MessageCirclePlus size={18} />
        Chat mới
      </button>


      <div className="sessionList">
        {sessions.map((s) => (
          <button
            key={s.id}
            onClick={() => onSelect(s)}
            className={`sessionItem ${selected?.id === s.id ? "active" : ""}`}
          >
            <span>{s.title}</span>
            <small>{new Date(s.updated_at).toLocaleString("vi-VN")}</small>
          </button>
        ))}
      </div>

      <div className="sideFooter">
        <div className="safeBadge">
          <ShieldCheck size={16} />
          Bộ lọc an toàn bật
        </div>
        <button className="logoutBtn" onClick={onLogout}>
          <LogOut size={16} />
          Đăng xuất
        </button>
      </div>
    </aside>
  );
}

function Chat({ user, onLogout }) {
  const [sessions, setSessions] = useState([]);
  const [selected, setSelected] = useState(null);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [answering, setAnswering] = useState(false);
  const [error, setError] = useState("");
  const bottomRef = useRef(null);

  async function refreshSessions() {
    const data = await api.listSessions();
    const list = data.sessions || [];
    setSessions(list);

    if (!selected && list.length > 0) {
      setSelected(list[0]);
      return;
    }

    if (list.length === 0) {
      const s = await api.createSession();
      setSessions([s]);
      setSelected(s);
    }
  }

  async function loadMessages(session) {
    if (!session) return;
    const data = await api.getMessages(session.id);
    setMessages(data.messages || []);
  }

  useEffect(() => {
    refreshSessions().catch((err) => setError(err.message));
  }, []);

  useEffect(() => {
    if (selected) {
      loadMessages(selected).catch((err) => setError(err.message));
    }
  }, [selected?.id]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, answering]);

  async function newChat() {
    const s = await api.createSession();
    setSessions((prev) => [s, ...prev]);
    setSelected(s);
    setMessages([]);
  }


  async function submit(e) {
    e.preventDefault();

    const text = input.trim();
    if (!text || !selected || answering) return;

    setInput("");
    setAnswering(true);
    setError("");

    const temp = {
      id: "temp-" + Date.now(),
      role: "user",
      content: text,
      metadata_json: {},
      created_at: new Date().toISOString()
    };

    setMessages((prev) => [...prev, temp]);

    try {
      const data = await api.sendMessage(selected.id, text);
      setMessages((prev) => [
        ...prev.filter((m) => m.id !== temp.id),
        data.user_message,
        data.assistant_message
      ]);
      await refreshSessions();
    } catch (err) {
      setError(err.message);
      setMessages((prev) => prev.filter((m) => m.id !== temp.id));
    } finally {
      setAnswering(false);
    }
  }


  return (
    <div className="app">
      <Sidebar
        sessions={sessions}
        selected={selected}
        onSelect={setSelected}
        onNew={newChat}
        onLogout={onLogout}
      />

      <main className="main">
        <header className="topbar">
          <div>
            <h2>{selected?.title || "Cuộc trò chuyện mới"}</h2>
            <p>Xin chào {user?.name || "bạn"} · Local Qwen2.5 7B · RAG bật</p>
          </div>
          <div className="topPill">
            <Sparkles size={17} />
            Giao diện mới
          </div>
        </header>

        {error && <div className="topError">{error}</div>}

        <section className="messages">

          {messages.map((m) => (
            <Message key={m.id} message={m} />
          ))}

          {answering && (
            <div className="messageRow left">
              <div className="avatar botAvatar">
                <Bot size={18} />
              </div>
              <div className="bubble botBubble typing">
                <span></span><span></span><span></span>
              </div>
            </div>
          )}

          <div ref={bottomRef} />
        </section>

        <div className="composerWrap">
          <form className="composer" onSubmit={submit}>
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Nhập câu hỏi thai sản bằng tiếng Việt..."
              rows={1}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  submit(e);
                }
              }}
            />
            <button disabled={!input.trim() || answering}>
              <Send size={19} />
            </button>
          </form>

          <p className="medicalDisclaimer">
            Thông tin từ chatbot chỉ mang tính tham khảo, không thay thế bác sĩ hoặc chẩn đoán y khoa.
            Nếu có dấu hiệu bất thường, mẹ nên liên hệ bác sĩ hoặc đến cơ sở y tế.
          </p>
        </div>
      </main>
    </div>
  );
}

export default function App() {
  const [loggedIn, setLoggedIn] = useState(Boolean(getToken()));
  const [user, setUser] = useState({ name: "Mẹ Bầu Demo" });

  function logout() {
    clearToken();
    setLoggedIn(false);
    setUser(null);
  }

  if (!loggedIn) {
    return (
      <Login
        onLogin={(u) => {
          setUser(u);
          setLoggedIn(true);
        }}
      />
    );
  }

  return <Chat user={user} onLogout={logout} />;
}
