import { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

const STORAGE_KEY = "lex-verify:consultations";
const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

const promptCards = [
  {
    icon: BookIcon,
    label: "Check this citation",
    text: "Verify the citation 410 U.S. 113 and summarize its holding.",
  },
  {
    icon: SearchIcon,
    label: "Statutory question",
    text: "What are the elements of promissory estoppel under common law?",
  },
  {
    icon: DocumentIcon,
    label: "Document review",
    text: "Attach an NDA and ask: Are the indemnification clauses standard?",
  },
];

function createThread() {
  return {
    id: crypto.randomUUID(),
    title: "New consultation",
    updatedAt: Date.now(),
    messages: [],
  };
}

function loadThreads() {
  try {
    const stored = window.localStorage.getItem(STORAGE_KEY);
    const parsed = stored ? JSON.parse(stored) : [];
    return Array.isArray(parsed) && parsed.length > 0 ? parsed : [createThread()];
  } catch {
    return [createThread()];
  }
}

function classifyFile(file) {
  const name = file.name.toLowerCase();
  const type = file.type.toLowerCase();

  if (type.startsWith("image/")) return "image";
  if (type === "application/pdf" || name.endsWith(".pdf")) return "pdf";
  if (name.endsWith(".xls") || name.endsWith(".xlsx") || name.endsWith(".csv")) return "spreadsheet";
  if (name.endsWith(".doc") || name.endsWith(".docx") || name.endsWith(".txt")) return "document";
  return "file";
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function deriveTitle(text, attachments) {
  const source = text.trim() || attachments[0]?.name || "New consultation";
  return source.length > 48 ? `${source.slice(0, 48)}...` : source;
}

export default function App() {
  const [threads, setThreads] = useState(loadThreads);
  const [activeId, setActiveId] = useState(() => threads[0].id);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);

  useEffect(() => {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(threads));
  }, [threads]);

  const activeThread = threads.find((thread) => thread.id === activeId) || threads[0];
  const sortedThreads = useMemo(
    () => [...threads].sort((a, b) => b.updatedAt - a.updatedAt),
    [threads],
  );

  function updateActiveThread(updater) {
    setThreads((current) =>
      current.map((thread) => (thread.id === activeThread.id ? updater(thread) : thread)),
    );
  }

  function handleNewThread() {
    const emptyThread = threads.find((thread) => thread.messages.length === 0);

    if (emptyThread) {
      setActiveId(emptyThread.id);
      setSidebarOpen(false);
      return;
    }

    const fresh = createThread();
    setThreads((current) => [fresh, ...current]);
    setActiveId(fresh.id);
    setSidebarOpen(false);
  }

  function handleDeleteThread(id) {
    setThreads((current) => {
      const remaining = current.filter((thread) => thread.id !== id);

      if (remaining.length === 0) {
        const fresh = createThread();
        setActiveId(fresh.id);
        return [fresh];
      }

      if (id === activeId) {
        setActiveId(remaining[0].id);
      }

      return remaining;
    });
  }

  function handleSelectThread(id) {
    setActiveId(id);
    setSidebarOpen(false);
  }

  async function handleSend(text, attachments) {
    const trimmed = text.trim();
    if (!trimmed && attachments.length === 0) return;

    const userMessage = {
      id: crypto.randomUUID(),
      role: "user",
      text: trimmed,
      attachments,
      createdAt: Date.now(),
    };
    const loadingId = crypto.randomUUID();

    let threadMessages = [];

    setThreads((current) =>
      current.map((thread) => {
        if (thread.id !== activeId) return thread;

        // Capture fresh messages from this specific thread only
        // This prevents stale closure from reading another thread's messages
        threadMessages = thread.messages;

        return {
          ...thread,
          title: thread.messages.length === 0 ? deriveTitle(trimmed, attachments) : thread.title,
          updatedAt: Date.now(),
          messages: [
            ...thread.messages,
            userMessage,
            { id: loadingId, role: "assistant", text: "", loading: true, attachments: [], createdAt: Date.now() },
          ],
        };
      })
    );

    try {
      // Convert attachments to base64 for backend (Gemini vision)
      // Only convert files that have a raw fileObject — display-only chips skip this
      const encodedAttachments = await Promise.all(
        attachments
          .filter((a) => a.fileObject)
          .map(async (a) => {
            const base64 = await new Promise((resolve, reject) => {
              const reader = new FileReader();
              reader.onload = () => resolve(reader.result.split(",")[1]);
              reader.onerror = () => reject(new Error(`Failed to read ${a.name}`));
              reader.readAsDataURL(a.fileObject);
            });
            return { base64_data: base64, mime_type: a.type, name: a.name };
          })
      );

      // Build conversation history — only include completed, non-empty messages
      // from THIS thread only (threadMessages captured from fresh state above)
      const history = [
        ...threadMessages
          .filter((m) => !m.loading && !m.isError && m.text && m.text.trim().length > 0)
          .map((m) => ({
            role: m.role === "user" ? "user" : "assistant",
            content: m.text.trim(),
          })),
        { role: "user", content: trimmed },
      ];

      const res = await fetch(`${API_BASE}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: trimmed,
          conversation_history: history,
          attachments: encodedAttachments,
        }),
      });

      if (!res.ok) throw new Error(`Server error: ${res.status}`);
      const data = await res.json();

      // Replace loading placeholder with real response
      setThreads((current) =>
        current.map((thread) => {
          if (thread.id !== activeId) return thread;
          return {
            ...thread,
            updatedAt: Date.now(),
            messages: thread.messages.map((m) =>
              m.id === loadingId
                ? {
                  ...m,
                  loading: false,
                  text: data.answer || data.response || data.message || JSON.stringify(data),
                  trustLevel: data.trust_level || data.trustLevel || null,
                  sources: data.sources || data.citations || [],
                }
                : m
            ),
          };
        })
      );
    } catch (err) {
      // Replace loading placeholder with error message
      setThreads((current) =>
        current.map((thread) => {
          if (thread.id !== activeId) return thread;
          return {
            ...thread,
            messages: thread.messages.map((m) =>
              m.id === loadingId
                ? {
                  ...m,
                  loading: false,
                  text: "Unable to reach the server. Please check your connection and try again.",
                  isError: true,
                  attachments: [],
                }
                : m
            ),
          };
        })
      );
      console.error("flowZint API error:", err);
    }
  }

  return (
    <div className="app-shell">
      <Sidebar
        threads={sortedThreads}
        activeId={activeThread.id}
        isCollapsed={sidebarCollapsed}
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        onDelete={handleDeleteThread}
        onNew={handleNewThread}
        onSelect={handleSelectThread}
        onToggleCollapse={() => setSidebarCollapsed((current) => !current)}
      />

      <main className="workspace">
        <Topbar title={activeThread.title} onOpenSidebar={() => setSidebarOpen(true)} />
        <ChatArea thread={activeThread} onSend={handleSend} />
      </main>
    </div>
  );
}

function Sidebar({ threads, activeId, isCollapsed, isOpen, onClose, onDelete, onNew, onSelect, onToggleCollapse }) {
  return (
    <>
      <button
        className={`sidebar-scrim ${isOpen ? "visible" : ""}`}
        aria-label="Close consultations"
        onClick={onClose}
      />
      <aside className={`sidebar ${isCollapsed ? "collapsed" : ""} ${isOpen ? "open" : ""}`}>
        <div className="brand">
          <div className="brand-mark">
            <ScaleIcon />
          </div>
          <div className="brand-copy">
            <div className="brand-name">Lex Verify</div>
            <div className="brand-kicker">Legal Research Assistant</div>
          </div>
          <button
            className="collapse-sidebar"
            type="button"
            aria-label={isCollapsed ? "Expand sidebar" : "Minimize sidebar"}
            onClick={onToggleCollapse}
          >
            {isCollapsed ? <ChevronRightIcon /> : <ChevronLeftIcon />}
          </button>
        </div>

        <button className="new-consultation" type="button" aria-label="New consultation" onClick={onNew}>
          <PlusIcon />
          <span>New consultation</span>
        </button>

        <div className="recent-title">Recent</div>

        <nav className="thread-list" aria-label="Consultation history">
          {threads.map((thread) => (
            <div className={`thread-item ${thread.id === activeId ? "active" : ""}`} key={thread.id}>
              <button className="thread-link" type="button" onClick={() => onSelect(thread.id)}>
                <span>{thread.title}</span>
                <small>
                  {new Date(thread.updatedAt).toLocaleString([], {
                    month: "short",
                    day: "numeric",
                    hour: "2-digit",
                    minute: "2-digit",
                  })}
                </small>
              </button>
              <button
                className="delete-thread"
                type="button"
                aria-label="Delete consultation"
                onClick={() => onDelete(thread.id)}
              >
                <TrashIcon />
              </button>
            </div>
          ))}
        </nav>

        <div className="sidebar-note">UI demo - not legal advice</div>
      </aside>
    </>
  );
}

function Topbar({ title, onOpenSidebar }) {
  return (
    <header className="topbar">
      <button className="mobile-menu" type="button" aria-label="Open consultations" onClick={onOpenSidebar}>
        <MenuIcon />
      </button>
      <div className="topbar-title">
        <h1>{title}</h1>
        <p>Citation checks - Document verification - Statutory questions</p>
      </div>
      <div className="session-pill">
        <ShieldIcon />
        Confidential session
      </div>
    </header>
  );
}

function ChatArea({ thread, onSend }) {
  const scrollRef = useRef(null);

  useEffect(() => {
    scrollRef.current?.scrollTo({
      top: scrollRef.current.scrollHeight,
      behavior: "smooth",
    });
  }, [thread.messages.length]);

  return (
    <section className="chat-container">
      <div className="chat-scroll" ref={scrollRef}>
        {thread.messages.length === 0 ? (
          <EmptyState />
        ) : (
          <div className="messages">
            {thread.messages.map((message) => (
              <MessageBubble message={message} key={message.id} />
            ))}
          </div>
        )}
      </div>
      <Composer onSend={onSend} />
    </section>
  );
}

function EmptyState() {
  return (
    <div className="empty-state">
      <div className="hero-copy">
        <h2>How can I help with your case?</h2>
        <p>Ask a legal question, verify a citation, or attach a document, spreadsheet, or photo for review.</p>
      </div>

      <div className="prompt-grid">
        {promptCards.map((card) => {
          const CardIcon = card.icon;

          return (
            <button className="prompt-card" type="button" key={card.label}>
              <CardIcon />
              <span>{card.label}</span>
              <p>{card.text}</p>
            </button>
          );
        })}
      </div>
    </div>
  );
}

const TRUST_CONFIG = {
  GREEN: { label: "Verified", color: "#1a7a4a", bg: "rgba(26,122,74,0.10)", dot: "#1a7a4a" },
  AMBER: { label: "Use with caution", color: "#a06000", bg: "rgba(160,96,0,0.10)", dot: "#d97706" },
  RED: { label: "Low confidence", color: "#b91c1c", bg: "rgba(185,28,28,0.10)", dot: "#ef4444" },
};

function TrustBadge({ level }) {
  const cfg = TRUST_CONFIG[level?.toUpperCase()];
  if (!cfg) return null;
  return (
    <span style={{
      display: "inline-flex", alignItems: "center", gap: 6,
      padding: "3px 10px", borderRadius: 999, fontSize: 11, fontWeight: 700,
      color: cfg.color, background: cfg.bg, marginBottom: 8,
    }}>
      <span style={{ width: 7, height: 7, borderRadius: "50%", background: cfg.dot, display: "inline-block" }} />
      {cfg.label}
    </span>
  );
}
function LoadingDots() {
  console.log("LoadingDots mounted");

  return (
    <div className="typing-indicator">
      <span />
      <span />
      <span />
    </div>
  );
}
function MessageBubble({ message }) {
  const isUser = message.role === "user";

  return (
    <article className={`message-row ${isUser ? "user-message" : "assistant-message"}`}>
      <div className="message-bubble" style={message.isError ? { opacity: 0.7 } : {}}>
        {message.attachments?.length > 0 && (
          <div className="attached-list">
            {message.attachments.map((attachment) => (
              <AttachmentChip attachment={attachment} isInMessage key={attachment.id} />
            ))}
          </div>
        )}
        {message.loading ? (
          <LoadingDots />
        ) : (
          <>
            {message.trustLevel && <TrustBadge level={message.trustLevel} />}
            {message.text && <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.text}</ReactMarkdown>}
            {message.sources?.length > 0 && (
              <div style={{ marginTop: 10, display: "flex", flexDirection: "column", gap: 4 }}>
                <span style={{ fontSize: 10, fontWeight: 700, letterSpacing: "0.1em", textTransform: "uppercase", opacity: 0.5 }}>Sources</span>
                {message.sources.map((src, i) => (
                  <span key={i} style={{ fontSize: 12, opacity: 0.7 }}>
                    {typeof src === "string" ? src : src.title || src.case_name || JSON.stringify(src)}
                  </span>
                ))}
              </div>
            )}
          </>
        )}
      </div>
    </article>
  );
}

function Composer({ onSend }) {
  const [text, setText] = useState("");
  const [attachments, setAttachments] = useState([]);
  const fileInputRef = useRef(null);
  const textareaRef = useRef(null);
  const canSend = text.trim().length > 0 || attachments.length > 0;

  function addFiles(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;

    const ALLOWED = ["image/jpeg", "image/png", "image/webp", "image/gif", "application/pdf"];
    const MAX_SIZE = 10 * 1024 * 1024;
    const errors = [];
    const valid = [];

    for (const file of files) {
      if (!ALLOWED.includes(file.type)) {
        errors.push(`${file.name}: only PDF and images (JPEG, PNG, WEBP, GIF) supported`);
        continue;
      }
      if (file.size > MAX_SIZE) {
        errors.push(`${file.name}: too large (max 10MB)`);
        continue;
      }
      valid.push(file);
    }

    if (errors.length > 0) alert(errors.join("\n"));
    if (valid.length === 0) return;

    setAttachments((current) => [
      ...current,
      ...valid.map((file) => ({
        id: crypto.randomUUID(),
        name: file.name,
        size: file.size,
        type: file.type,
        kind: classifyFile(file),
        fileObject: file,
      })),
    ]);
  }

  function removeAttachment(id) {
    setAttachments((current) => current.filter((attachment) => attachment.id !== id));
  }

  function submit() {
    if (!canSend) return;

    onSend(text, attachments);
    setText("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }
    setAttachments([]);
    if (fileInputRef.current) fileInputRef.current.value = "";
    window.setTimeout(() => textareaRef.current?.focus(), 0);
  }

  function handleKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submit();
    }
  }

  return (
    <div className="composer-wrap">
      {attachments.length > 0 && (
        <div className="attachment-tray">
          {attachments.map((attachment) => (
            <AttachmentChip
              attachment={attachment}
              key={attachment.id}
              onRemove={() => removeAttachment(attachment.id)}
            />
          ))}
        </div>
      )}

      <div className="composer-input-row">
        <button
          className="attach-button"
          type="button"
          onClick={() => fileInputRef.current?.click()}
          title="Attach files: PDF, DOCX, XLSX, CSV, images"
        >
          <PaperclipIcon />
        </button>

        <textarea
          ref={textareaRef}
          rows={1}
          value={text}
          onChange={(event) => {
            setText(event.target.value);
            const textarea = event.target;
            textarea.style.height = "auto";
            textarea.style.height = `${Math.min(textarea.scrollHeight, 120)}px`;
          }}
          onKeyDown={handleKeyDown}
          className="composer-textarea"
        />

        <button
          className="send-button"
          type="button"
          disabled={!canSend}
          aria-label="Send message"
          onClick={submit}
        >
          <SendIcon />
        </button>

        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept=".pdf,.doc,.docx,.txt,.xls,.xlsx,.csv,image/*"
          onChange={(event) => addFiles(event.target.files)}
          style={{ display: "none" }}
        />
      </div>
    </div>
  );
}

function AttachmentChip({ attachment, isInMessage = false, onRemove }) {
  const IconComponent = {
    image: ImageIcon,
    pdf: DocumentIcon,
    spreadsheet: SpreadsheetIcon,
    document: DocumentIcon,
    file: FileIcon,
  }[attachment.kind];

  return (
    <div className={`attachment-chip ${isInMessage ? "in-message" : ""}`}>
      <IconComponent />
      <span>{attachment.name}</span>
      <small>{formatBytes(attachment.size)}</small>
      {onRemove && (
        <button type="button" aria-label="Remove attachment" onClick={onRemove}>
          <CloseIcon />
        </button>
      )}
    </div>
  );
}

function SvgIcon({ children }) {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
      {children}
    </svg>
  );
}

function ScaleIcon() {
  return (
    <SvgIcon>
      <path d="M12 3v18" />
      <path d="M6 7h12" />
      <path d="M6 7 3 14h6L6 7Z" />
      <path d="M18 7 15 14h6l-3-7Z" />
      <path d="M8 21h8" />
    </SvgIcon>
  );
}

function PlusIcon() {
  return (
    <SvgIcon>
      <path d="M12 5v14" />
      <path d="M5 12h14" />
    </SvgIcon>
  );
}

function TrashIcon() {
  return (
    <SvgIcon>
      <path d="M4 7h16" />
      <path d="M10 11v6" />
      <path d="M14 11v6" />
      <path d="M6 7l1 14h10l1-14" />
      <path d="M9 7V4h6v3" />
    </SvgIcon>
  );
}

function ShieldIcon() {
  return (
    <SvgIcon>
      <path d="M12 3 5 6v6c0 4.4 2.8 7.4 7 9 4.2-1.6 7-4.6 7-9V6l-7-3Z" />
      <path d="m9 12 2 2 4-5" />
    </SvgIcon>
  );
}

function BookIcon() {
  return (
    <SvgIcon>
      <path d="M5 5.5A2.5 2.5 0 0 1 7.5 3H20v15H7.5A2.5 2.5 0 0 0 5 20.5v-15Z" />
      <path d="M5 20.5A2.5 2.5 0 0 1 7.5 18H20" />
    </SvgIcon>
  );
}

function SearchIcon() {
  return (
    <SvgIcon>
      <circle cx="11" cy="11" r="6" />
      <path d="m16 16 4 4" />
    </SvgIcon>
  );
}

function DocumentIcon() {
  return (
    <SvgIcon>
      <path d="M7 3h7l4 4v14H7V3Z" />
      <path d="M14 3v5h5" />
      <path d="M9 13h6" />
      <path d="M9 17h6" />
    </SvgIcon>
  );
}

function SpreadsheetIcon() {
  return (
    <SvgIcon>
      <path d="M5 3h14v18H5V3Z" />
      <path d="M5 9h14" />
      <path d="M5 15h14" />
      <path d="M10 3v18" />
    </SvgIcon>
  );
}

function ImageIcon() {
  return (
    <SvgIcon>
      <path d="M5 5h14v14H5V5Z" />
      <path d="m8 16 3-3 2 2 2-3 3 4" />
      <circle cx="9" cy="9" r="1.3" />
    </SvgIcon>
  );
}

function FileIcon() {
  return (
    <SvgIcon>
      <path d="M7 3h7l4 4v14H7V3Z" />
      <path d="M14 3v5h5" />
    </SvgIcon>
  );
}

function PaperclipIcon() {
  return (
    <SvgIcon>
      <path d="m21 11-8.5 8.5a5 5 0 0 1-7-7L14 4a3.2 3.2 0 0 1 4.5 4.5L10 17a1.4 1.4 0 0 1-2-2l8-8" />
    </SvgIcon>
  );
}

function SendIcon() {
  return (
    <SvgIcon>
      <path d="M21 3 10 14" />
      <path d="m21 3-7 18-4-7-7-4 18-7Z" />
    </SvgIcon>
  );
}

function CloseIcon() {
  return (
    <SvgIcon>
      <path d="m6 6 12 12" />
      <path d="M18 6 6 18" />
    </SvgIcon>
  );
}

function MenuIcon() {
  return (
    <SvgIcon>
      <path d="M4 7h16" />
      <path d="M4 12h16" />
      <path d="M4 17h16" />
    </SvgIcon>
  );
}

function ChevronLeftIcon() {
  return (
    <SvgIcon>
      <path d="m15 18-6-6 6-6" />
    </SvgIcon>
  );
}

function ChevronRightIcon() {
  return (
    <SvgIcon>
      <path d="m9 18 6-6-6-6" />
    </SvgIcon>
  );
}