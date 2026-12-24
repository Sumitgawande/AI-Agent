import { useCallback, useEffect, useRef, useState } from "react";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "/api";
const CONVERSATIONS_KEY = "secure-score-conversations-v1";
const ACTIVE_CONVERSATION_KEY = "secure-score-active-conversation-v1";

const suggestions = [
  "What is the ITO group secure score?",
  "Which table stores group secure scores?",
  "What columns hold the score and reporting date?",
];

function createConversation() {
  return {
    id: crypto.randomUUID(),
    title: "New conversation",
    updatedAt: new Date().toISOString(),
  };
}

function getInitialConversationState() {
  let conversations = [];
  try {
    const saved = JSON.parse(localStorage.getItem(CONVERSATIONS_KEY) ?? "[]");
    if (Array.isArray(saved)) {
      conversations = saved.filter(
        (item) =>
          typeof item?.id === "string" &&
          typeof item?.title === "string" &&
          typeof item?.updatedAt === "string",
      );
    }
  } catch {
    conversations = [];
  }

  if (conversations.length === 0) {
    conversations = [createConversation()];
  }

  const savedActiveId = localStorage.getItem(ACTIVE_CONVERSATION_KEY);
  const activeConversationId = conversations.some(
    (conversation) => conversation.id === savedActiveId,
  )
    ? savedActiveId
    : conversations[0].id;

  return { conversations, activeConversationId };
}

function Icon({ name, size = 18 }) {
  const common = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.8,
    strokeLinecap: "round",
    strokeLinejoin: "round",
    "aria-hidden": true,
  };

  if (name === "spark") {
    return (
      <svg {...common}>
        <path d="m12 3 1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3Z" />
        <path d="m19 15 .9 2.1L22 18l-2.1.9L19 21l-.9-2.1L16 18l2.1-.9L19 15Z" />
      </svg>
    );
  }
  if (name === "send") {
    return (
      <svg {...common}>
        <path d="m22 2-7 20-4-9-9-4Z" />
        <path d="M22 2 11 13" />
      </svg>
    );
  }
  if (name === "database") {
    return (
      <svg {...common}>
        <ellipse cx="12" cy="5" rx="8" ry="3" />
        <path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5" />
        <path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3" />
      </svg>
    );
  }
  if (name === "clock") {
    return (
      <svg {...common}>
        <circle cx="12" cy="12" r="9" />
        <path d="M12 7v5l3 2" />
      </svg>
    );
  }
  if (name === "check") {
    return (
      <svg {...common}>
        <path d="m5 12 4 4L19 6" />
      </svg>
    );
  }
  return null;
}

function Metric({ icon, label, value, tone = "" }) {
  return (
    <div className="metric">
      <span className={`metric-icon ${tone}`}>
        <Icon name={icon} size={16} />
      </span>
      <span className="metric-copy">
        <span className="metric-label">{label}</span>
        <span className="metric-value">{value}</span>
      </span>
    </div>
  );
}

function AssistantMark({ small = false }) {
  return (
    <span className={`assistant-mark${small ? " assistant-mark-small" : ""}`}>
      <Icon name="spark" size={small ? 16 : 20} />
    </span>
  );
}

export default function App() {
  const [initialConversationState] = useState(getInitialConversationState);
  const [conversations, setConversations] = useState(
    initialConversationState.conversations,
  );
  const [activeConversationId, setActiveConversationId] = useState(
    initialConversationState.activeConversationId,
  );
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [progressMessage, setProgressMessage] = useState("");
  const [pendingApproval, setPendingApproval] = useState(null);
  const [isLoadingHistory, setIsLoadingHistory] = useState(false);
  const [backendOnline, setBackendOnline] = useState(null);
  const [connectionError, setConnectionError] = useState("");
  const inputRef = useRef(null);
  const conversationRef = useRef(null);
  const activeConversation = conversations.find(
    (conversation) => conversation.id === activeConversationId,
  );

  useEffect(() => {
    localStorage.setItem(CONVERSATIONS_KEY, JSON.stringify(conversations));
  }, [conversations]);

  useEffect(() => {
    if (activeConversationId) {
      localStorage.setItem(ACTIVE_CONVERSATION_KEY, activeConversationId);
    }
  }, [activeConversationId]);

  const checkBackend = useCallback(async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/`);
      if (!response.ok) {
        throw new Error(`Backend returned HTTP ${response.status}`);
      }
      setBackendOnline(true);
      setConnectionError("");
    } catch (error) {
      setBackendOnline(false);
      setConnectionError(
        error instanceof Error ? error.message : "Could not reach the backend",
      );
    }
  }, []);

  useEffect(() => {
    checkBackend();
  }, [checkBackend]);

  useEffect(() => {
    let cancelled = false;

    async function restoreConversationList() {
      try {
        const response = await fetch(`${API_BASE_URL}/conversations`);
        if (!response.ok) {
          throw new Error(
            `Could not load saved conversations (HTTP ${response.status})`,
          );
        }

        const savedConversations = await response.json();
        if (!Array.isArray(savedConversations)) {
          throw new Error("The backend returned an invalid conversation list.");
        }

        if (cancelled) return;

        const localConversations = initialConversationState.conversations;
        const localById = new Map(
          localConversations.map((conversation) => [
            conversation.id,
            conversation,
          ]),
        );
        const persistedConversations = savedConversations.map((conversation) => {
          const local = localById.get(conversation.conversation_id);
          return {
            id: conversation.conversation_id,
            title:
              local && local.title !== "New conversation"
                ? local.title
                : conversation.title,
            updatedAt: conversation.updated_at || new Date().toISOString(),
          };
        });
        const persistedIds = new Set(
          persistedConversations.map((conversation) => conversation.id),
        );
        const mergedConversations = [
          ...persistedConversations,
          ...localConversations.filter(
            (conversation) => !persistedIds.has(conversation.id),
          ),
        ];

        setConversations(mergedConversations);
        const savedActiveId = localStorage.getItem(ACTIVE_CONVERSATION_KEY);
        const nextActiveId = persistedIds.has(savedActiveId)
          ? savedActiveId
          : persistedConversations[0]?.id;
        if (nextActiveId) {
          setActiveConversationId(nextActiveId);
        }
      } catch (error) {
        if (!cancelled) {
          setConnectionError(
            error instanceof Error
              ? error.message
              : "Could not load saved conversations.",
          );
        }
      }
    }

    restoreConversationList();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;

    async function restoreConversation() {
      setMessages([]);
      setConnectionError("");
      setIsLoadingHistory(true);

      try {
        const response = await fetch(
          `${API_BASE_URL}/conversations/${activeConversationId}`,
        );

        if (response.status === 404) {
          return;
        }
        if (!response.ok) {
          throw new Error(
            `Could not restore conversation (HTTP ${response.status})`,
          );
        }

        const data = await response.json();
        if (!cancelled) {
          setMessages(
            data.messages.map((message) => ({
              id: crypto.randomUUID(),
              role: message.role,
              text: message.content,
              ttft: null,
              judgeScore: null,
              judgeReasoning: "",
            })),
          );
        }
      } catch (error) {
        if (!cancelled) {
          setConnectionError(
            error instanceof Error
              ? error.message
              : "Could not restore conversation",
          );
        }
      } finally {
        if (!cancelled) {
          setIsLoadingHistory(false);
        }
      }
    }

    restoreConversation();
    return () => {
      cancelled = true;
    };
  }, [activeConversationId]);

  useEffect(() => {
    conversationRef.current?.scrollTo({
      top: conversationRef.current.scrollHeight,
      behavior: "smooth",
    });
  }, [messages, isSending]);

  async function submitQuestion(rawQuestion) {
    const text = rawQuestion.trim();
    if (!text || isSending || isLoadingHistory || pendingApproval) return;

    const assistantId = crypto.randomUUID();
    setProgressMessage("Preparing your question...");
    setMessages((current) => [
      ...current,
      { id: crypto.randomUUID(), role: "user", text },
    ]);
    setConversations((current) =>
      current.map((conversation) =>
        conversation.id === activeConversationId
          ? {
              ...conversation,
              title:
                conversation.title === "New conversation"
                  ? text.slice(0, 42)
                  : conversation.title,
              updatedAt: new Date().toISOString(),
            }
          : conversation,
      ),
    );
    setQuestion("");
    setIsSending(true);

    const controller = new AbortController();
    const timeoutId = window.setTimeout(
      () => controller.abort(),
      10 * 60 * 1000,
    );

    try {
      const response = await fetch(`${API_BASE_URL}/ask/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: text,
          conversation_id: activeConversationId,
        }),
        signal: controller.signal,
      });

      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : `Request failed with HTTP ${response.status}`,
        );
      }
      if (!response.body) {
        throw new Error("The browser did not provide a readable response stream.");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let completed = false;
      let approvalRequest = null;

      function handleLine(line) {
        if (!line.trim()) return;

        const event = JSON.parse(line);
        if (event.type === "progress") {
          setProgressMessage(event.message ?? "Working on your question...");
        } else if (event.type === "approval_required") {
          if (!Array.isArray(event.approval?.tools)) {
            throw new Error("The server sent an invalid approval request.");
          }
          approvalRequest = event.approval;
        } else if (event.type === "done") {
          if (typeof event.answer !== "string" || !event.answer.trim()) {
            throw new Error("The server returned an invalid answer.");
          }
          completed = true;
          setMessages((current) => [
            ...current,
            {
              id: assistantId,
              role: "assistant",
              text: event.answer,
              ttft: Number.isFinite(event.ttft) ? event.ttft : null,
              judgeScore: Number.isFinite(event.judge_score)
                ? event.judge_score
                : null,
              judgeReasoning: event.judge_reasoning ?? "",
              evidenceStatus: event.evidence_status,
            },
          ]);
        } else if (event.type === "error") {
          throw new Error(event.detail ?? "The streamed request failed.");
        }
      }

      while (true) {
        const { value, done } = await reader.read();
        if (value) {
          buffer += decoder.decode(value, { stream: true });
        }
        if (done) {
          buffer += decoder.decode();
        }

        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";
        lines.forEach(handleLine);
        if (done) break;
      }

      if (buffer.trim()) handleLine(buffer);
      if (approvalRequest) {
        setPendingApproval({
          approval: approvalRequest,
          conversationId: activeConversationId,
          assistantId,
        });
        setBackendOnline(true);
        setConnectionError("");
        return;
      }
      if (!completed) {
        throw new Error("The response stream ended before completion.");
      }

      setBackendOnline(true);
      setConnectionError("");
    } catch (error) {
      const detail =
        error instanceof Error && error.name === "AbortError"
          ? "The request timed out after 10 minutes."
          : error instanceof Error
            ? error.message
            : "Something went wrong while contacting the backend.";
      setMessages((current) => [
        ...current.filter(
          (message) => message.id !== assistantId || message.text,
        ),
        {
          id: crypto.randomUUID(),
          role: "error",
          text: detail,
        },
      ]);
      await checkBackend();
    } finally {
      window.clearTimeout(timeoutId);
      setProgressMessage("");
      setIsSending(false);
      inputRef.current?.focus();
    }
  }

  async function resolveApproval(approved) {
    if (!pendingApproval || isSending) return;

    const pending = pendingApproval;
    setIsSending(true);
    setProgressMessage(
      approved ? "Resuming the approved action..." : "Recording your decision...",
    );

    const controller = new AbortController();
    const timeoutId = window.setTimeout(
      () => controller.abort(),
      10 * 60 * 1000,
    );

    try {
      const response = await fetch(
        `${API_BASE_URL}/conversations/${pending.conversationId}/approval`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ approved }),
          signal: controller.signal,
        },
      );
      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : `Approval request failed with HTTP ${response.status}`,
        );
      }

      if (data.status === "approval_required") {
        if (!Array.isArray(data.approval?.tools)) {
          throw new Error("The server sent an invalid approval request.");
        }
        setPendingApproval({ ...pending, approval: data.approval });
        return;
      }

      if (
        data.status !== "completed" ||
        typeof data.answer !== "string" ||
        !data.answer.trim()
      ) {
        throw new Error("The server returned an invalid approval result.");
      }

      setMessages((current) => [
        ...current,
        {
          id: pending.assistantId,
          role: "assistant",
          text: data.answer,
          ttft: null,
          judgeScore: null,
          judgeReasoning: "",
          evidenceStatus: data.evidence_status,
        },
      ]);
      setPendingApproval(null);
      setBackendOnline(true);
      setConnectionError("");
    } catch (error) {
      const detail =
        error instanceof Error && error.name === "AbortError"
          ? "The approval request timed out after 10 minutes."
          : error instanceof Error
            ? error.message
            : "Could not submit the approval decision.";
      setMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          role: "error",
          text: detail,
        },
      ]);
    } finally {
      window.clearTimeout(timeoutId);
      setProgressMessage("");
      setIsSending(false);
    }
  }

  function handleSubmit(event) {
    event.preventDefault();
    submitQuestion(question);
  }

  function startNewConversation() {
    if (isSending || pendingApproval) return;
    const conversation = createConversation();
    setConversations((current) => [conversation, ...current]);
    setActiveConversationId(conversation.id);
    setMessages([]);
    setQuestion("");
  }

  function openConversation(conversationId) {
    if (
      isSending ||
      pendingApproval ||
      conversationId === activeConversationId
    ) return;
    setActiveConversationId(conversationId);
  }

  const isEmpty = messages.length === 0;

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="/" aria-label="Secure Score Assistant home">
          <span className="brand-icon">
            <Icon name="spark" size={21} />
          </span>
          <span className="brand-name">
            secure<span>score</span>
          </span>
        </a>

        <div className="sidebar-section-label">WORKSPACE</div>
        <button className="workspace-button" type="button">
          <span className="workspace-avatar">S</span>
          <span className="workspace-copy">
            <span className="workspace-title">Score workspace</span>
            <span className="workspace-subtitle">AI data assistant</span>
          </span>
          <span className="workspace-chevron">⌄</span>
        </button>

        <div className="sidebar-section-label tools-label">CONNECTED TO</div>
        <div className="connection-item">
          <span className="connection-icon db-icon">
            <Icon name="database" size={16} />
          </span>
          <span className="connection-copy">
            <span>PostgreSQL</span>
            <span>via MCP tools</span>
          </span>
          <span className="connection-light" />
        </div>
        <div className="connection-item">
          <span className="connection-icon rag-icon">
            <Icon name="spark" size={16} />
          </span>
          <span className="connection-copy">
            <span>Schema search</span>
            <span>FAISS · local</span>
          </span>
          <span className="connection-light" />
        </div>

        <div className="conversation-section">
          <div className="conversation-section-heading">
            <div className="sidebar-section-label">CONVERSATIONS</div>
            <button
              className="sidebar-new-conversation"
              onClick={startNewConversation}
              type="button"
              disabled={isSending || Boolean(pendingApproval)}
              aria-label="Start a new conversation"
              title="Start a new conversation"
            >
              +
            </button>
          </div>
          <div className="conversation-nav-list">
            {conversations
              .slice()
              .sort(
                (left, right) =>
                  new Date(right.updatedAt).getTime() -
                  new Date(left.updatedAt).getTime(),
              )
              .map((conversation) => (
                <button
                  className={`conversation-nav-item${
                    conversation.id === activeConversationId
                      ? " conversation-nav-item-active"
                      : ""
                  }`}
                  key={conversation.id}
                  onClick={() => openConversation(conversation.id)}
                  type="button"
                  disabled={
                    isSending || isLoadingHistory || Boolean(pendingApproval)
                  }
                  title={conversation.title}
                >
                  <span className="conversation-nav-indicator" />
                  <span className="conversation-nav-title">
                    {conversation.title}
                  </span>
                </button>
              ))}
          </div>
        </div>

        <div className="sidebar-spacer" />
        <div className="sidebar-note">
          <div className="sidebar-note-icon">
            <Icon name="check" size={15} />
          </div>
          <p>Answers are grounded in your database and schema metadata.</p>
        </div>
        <div className="sidebar-footer">
          <span className="footer-avatar">AI</span>
          <span className="footer-user">
            <strong>Local assistant</strong>
            <span>Private workspace</span>
          </span>
          <span className="footer-menu">···</span>
        </div>
      </aside>

      <section className="main-panel">
        <header className="topbar">
          <div className="breadcrumbs">
            <span>Workspace</span>
            <span className="breadcrumb-divider">/</span>
            <strong>Ask assistant</strong>
          </div>
          <div className="topbar-actions">
            <div
              className={`status-pill ${
                backendOnline === false
                  ? "status-offline"
                  : backendOnline === null
                    ? "status-checking"
                    : ""
              }`}
              title={connectionError || "Backend connection status"}
            >
              <span className="status-dot" />
              {backendOnline === null
                ? "Checking backend"
                : backendOnline
                  ? "Backend connected"
                  : "Backend offline"}
            </div>
            <button
              className="icon-button"
              onClick={checkBackend}
              type="button"
              aria-label="Check backend connection"
              title="Check backend connection"
            >
              <svg
                width="17"
                height="17"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M20 7v5h-5" />
                <path d="M4 17v-5h5" />
                <path d="M5.6 9a7 7 0 0 1 11.6-2L20 12" />
                <path d="M4 12l2.8 5a7 7 0 0 0 11.6-2" />
              </svg>
            </button>
          </div>
        </header>

        <div className="conversation" ref={conversationRef}>
          {isLoadingHistory && isEmpty ? (
            <div className="history-loading">
              <span className="send-spinner" />
              Restoring saved conversation...
            </div>
          ) : isEmpty ? (
            <div className="welcome">
              <div className="welcome-orb">
                <span className="orb-ring orb-ring-one" />
                <span className="orb-ring orb-ring-two" />
                <AssistantMark />
              </div>
              <div className="eyebrow">
                <span className="eyebrow-dot" />
                YOUR SECURE SCORE DATA, IN CONTEXT
              </div>
              <h1>
                Ask your data
                <br />
                <span>anything.</span>
              </h1>
              <p className="welcome-description">
                Get grounded answers from your secure-score database. Ask about
                a live score or explore how your data is structured.
              </p>

              <div className="suggestion-heading">TRY ASKING</div>
              <div className="suggestion-list">
                {suggestions.map((suggestion, index) => (
                  <button
                    className="suggestion-card"
                    key={suggestion}
                    onClick={() => submitQuestion(suggestion)}
                    type="button"
                    disabled={
                      isSending ||
                      isLoadingHistory ||
                      Boolean(pendingApproval)
                    }
                  >
                    <span className={`suggestion-number suggestion-${index + 1}`}>
                      0{index + 1}
                    </span>
                    <span>{suggestion}</span>
                    <span className="suggestion-arrow">↗</span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="message-list">
              <div className="conversation-title">
                <div>
                  <span className="conversation-kicker">CONVERSATION</span>
                  <h1>{activeConversation?.title ?? "Your data assistant"}</h1>
                </div>
                <button
                  className="new-chat-button"
                  onClick={startNewConversation}
                  type="button"
                  disabled={isSending || Boolean(pendingApproval)}
                >
                  <span>＋</span> New conversation
                </button>
              </div>
              {messages.map((message) => (
                <article
                  className={`message-row message-${message.role}`}
                  key={message.id}
                >
                  <div className="message-avatar">
                    {message.role === "user" ? (
                      <span>Y</span>
                    ) : (
                      <AssistantMark small />
                    )}
                  </div>
                  <div className="message-content">
                    <div className="message-heading">
                      <strong>
                        {message.role === "user"
                          ? "You"
                          : message.role === "error"
                            ? "Request error"
                            : "Score assistant"}
                      </strong>
                      {message.role === "assistant" && (
                        <span className="message-tag">
                          {message.evidenceStatus === "supported"
                            ? "SUPPORTED RESPONSE"
                            : message.evidenceStatus === "insufficient"
                              ? "INSUFFICIENT EVIDENCE"
                              : "ASSISTANT RESPONSE"}
                        </span>
                      )}
                    </div>
                    <p className="message-text">{message.text}</p>
                    {message.role === "assistant" && (
                      <>
                        <div className="answer-metrics">
                          {message.ttft !== null && (
                            <Metric
                              icon="clock"
                              label="Time to first token"
                              value={`${message.ttft.toFixed(0)} ms`}
                            />
                          )}
                          {message.judgeScore !== null && (
                            <Metric
                              icon="check"
                              label="Judge groundedness"
                              value={`${(message.judgeScore * 100).toFixed(0)}%`}
                              tone="metric-green"
                            />
                          )}
                        </div>
                        {message.judgeReasoning && (
                          <details className="judge-details">
                            <summary>View evaluation reasoning</summary>
                            <p>{message.judgeReasoning}</p>
                          </details>
                        )}
                      </>
                    )}
                  </div>
                </article>
              ))}
              {pendingApproval?.conversationId === activeConversationId && (
                <article className="approval-card" aria-live="polite">
                  <div className="approval-card-heading">
                    <span className="approval-card-icon" aria-hidden="true">
                      !
                    </span>
                    <div>
                      <strong>Approval required</strong>
                      <p>
                        {pendingApproval.approval.message ??
                          "Review these tool calls before they run."}
                      </p>
                    </div>
                  </div>
                  <div className="approval-tool-list">
                    {pendingApproval.approval.tools.map((tool, index) => (
                      <section
                        className="approval-tool"
                        key={`${tool.name}-${index}`}
                      >
                        <strong>{tool.name}</strong>
                        <pre>{JSON.stringify(tool.args ?? {}, null, 2)}</pre>
                      </section>
                    ))}
                  </div>
                  <div className="approval-actions">
                    <button
                      className="approval-deny-button"
                      type="button"
                      onClick={() => resolveApproval(false)}
                      disabled={isSending}
                    >
                      Reject action
                    </button>
                    <button
                      className="approval-approve-button"
                      type="button"
                      onClick={() => resolveApproval(true)}
                      disabled={isSending}
                    >
                      Approve &amp; continue
                    </button>
                  </div>
                </article>
              )}
              {isSending && (
                <article className="message-row message-assistant">
                  <div className="message-avatar">
                    <AssistantMark small />
                  </div>
                  <div className="message-content">
                    <div className="message-heading">
                      <strong>Score assistant</strong>
                      <span className="message-tag">WORKING</span>
                    </div>
                    <div className="thinking-indicator">
                      <span />
                      <span />
                      <span />
                      <span className="thinking-label">
                        {progressMessage || "Working on your question..."}
                      </span>
                    </div>
                  </div>
                </article>
              )}
            </div>
          )}
        </div>

        <div className="composer-wrap">
          <form className="composer" onSubmit={handleSubmit}>
            <textarea
              ref={inputRef}
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  handleSubmit(event);
                }
              }}
              placeholder="Ask a question about your secure-score data..."
              rows={2}
              aria-label="Ask a question"
              disabled={
                isSending || isLoadingHistory || Boolean(pendingApproval)
              }
            />
            <div className="composer-bottom">
              <span className="composer-hint">
                <kbd>Enter</kbd> to send <span>·</span> <kbd>Shift + Enter</kbd>{" "}
                for a new line
              </span>
              <button
                className="send-button"
                type="submit"
                disabled={
                  !question.trim() ||
                  isSending ||
                  isLoadingHistory ||
                  Boolean(pendingApproval)
                }
                aria-label="Send question"
              >
                {isSending ? (
                  <span className="send-spinner" />
                ) : (
                  <>
                    Ask <Icon name="send" size={15} />
                  </>
                )}
              </button>
            </div>
          </form>
          <p className="privacy-note">
            <span className="privacy-lock">◆</span> Responses can be
            AI-generated. Verify important information against source data.
          </p>
        </div>
      </section>
    </main>
  );
}
