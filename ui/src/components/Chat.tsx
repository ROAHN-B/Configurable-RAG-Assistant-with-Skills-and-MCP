"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, API_URL, getCollections, getSkills, streamChat } from "@/lib/api";
import { buildHistory } from "@/lib/citations";
import { AUTO, NO_SKILL, initialSkill, pickerHint } from "@/lib/skills";
import type { ChatMessage, CollectionInfo, SkillInfo } from "@/lib/types";
import { Message } from "./Message";
import { Upload } from "./Upload";
import { Documents } from "./Documents";
import { Services } from "./Services"

const EXAMPLES = [
  "What are the three dimensions of the RAG Triad?",
  "What is the formula for Reciprocal Rank Fusion and what is the usual value of k?",
  "When does BM25 fail where dense search succeeds?",
];
const STORAGE_KEY = "rag.collection";
const SKILL_KEY = "rag.skill";
const SIDEBAR_KEY="rag.sidebar";
const ALL = "*"; // the API's way of saying "search every collection"

let counter = 0;
const newId = () => `m${Date.now()}-${counter++}`;

function remembered(key = STORAGE_KEY): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null; // storage can be blocked; the choice just is not remembered
  }
}

export function Chat() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [collections, setCollections] = useState<CollectionInfo[]>([]);
  const [collection, setCollection] = useState<string>("");
  const [skills, setSkills] = useState<SkillInfo[]>([]);
  const [skillErrors, setSkillErrors] = useState<Record<string, string>>({});
  const [skill, setSkill] = useState<string>(NO_SKILL);
  const [apiProblem, setApiProblem] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [managing, setManaging]= useState(false);
  const [menuOpen, setMenuOpen] = useState(true);
  const abort = useRef<AbortController | null>(null);
  const bottom = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const narrow = window.matchMedia("(max-width: 820px)").matches;
    setMenuOpen(narrow ? false : remembered(SIDEBAR_KEY) !== "closed");
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    getCollections(controller.signal)
      .then(({ collections: list, default: serverDefault }) => {
        setCollections(list);
        const names = list.map((c) => c.name);
        const saved = remembered();
        const pick =
          (saved && (saved === ALL || names.includes(saved)) ? saved : null) ??
          (serverDefault && names.includes(serverDefault) ? serverDefault : null) ??
          names[0] ??
          ALL;
        setCollection(pick);
      })
      .catch((error) => {
        if (!controller.signal.aborted) {
          setApiProblem(error instanceof ApiError ? error.message : `Cannot reach the API at ${API_URL}.`);
        }
      });
    return () => controller.abort();
  }, []);

  // Skills can be added or edited while the server runs, so the list is read again whenever the
  // picker is opened as well as at start-up.
  const loadSkills = useCallback((first: boolean, signal?: AbortSignal) => {
    getSkills(signal)
      .then(({ skills: list, errors }) => {
        setSkills(list);
        setSkillErrors(errors);
        setSkill((current) => (first ? initialSkill(remembered(SKILL_KEY), list) : initialSkill(current, list)));
      })
      .catch(() => {
        /* the collection request already reports an unreachable API */
      });
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    loadSkills(true, controller.signal);
    return () => controller.abort();
  }, [loadSkills]);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

// After an upload: read the list again (the collection may be new, or its counts changed) and select it.
const afterUpload = useCallback((name: string) => {
  getCollections()
    .then(({ collections: list }) => {
      setCollections(list);
      if (list.some((c) => c.name === name)) {
        setCollection(name);
        try {
          localStorage.setItem(STORAGE_KEY, name);
        } catch {
          /* not remembered */
        }
      }
    })
    .catch(() => {
      /* the upload itself worked; the list refreshes on the next page load */
    });
}, []);
// After a deletion: read the list again; if the selected collection is gone, fall back to another one.
const afterDelete = useCallback(() => {
  getCollections()
    .then(({ collections: list }) => {
      setCollections(list);
      setCollection((now) => (now === ALL || list.some((c) => c.name === now) ? now : (list[0]?.name ?? "")));
    })
    .catch(() => {
      /* the deletion worked; the list refreshes on the next page load */
    });
}, []);
    const toggleMenu = () => {
    setMenuOpen((open) => {
      try {
        localStorage.setItem(SIDEBAR_KEY, open ? "closed" : "open");
      } catch {
        /* not remembered */
      }
      return !open;
    });
  };
  const choose = (name: string) => {
    setCollection(name);
    try {
      localStorage.setItem(STORAGE_KEY, name);
    } catch {
      /* not remembered */
    }
  };

  const chooseSkill = (value: string) => {
    setSkill(value);
    try {
      localStorage.setItem(SKILL_KEY, value);
    } catch {
      /* not remembered */
    }
  };

  const send = useCallback(
    async (question: string, base: ChatMessage[]) => {
      const text = question.trim();
      if (!text) return;
      const history = buildHistory(base);
      const botId = newId();
      const user: ChatMessage = { id: newId(), role: "user", text, status: "done", citations: [], refused: false, stopped: false };
      const bot: ChatMessage = { id: botId, role: "assistant", text: "", status: "retrieving", citations: [], refused: false, stopped: false, autoSkill: skill === AUTO };
      setMessages([...base, user, bot]);
      setBusy(true);
      const controller = new AbortController();
      abort.current = controller;
      const patch = (change: Partial<ChatMessage> | ((m: ChatMessage) => Partial<ChatMessage>)) =>
        setMessages((all) => all.map((m) => (m.id === botId ? { ...m, ...(typeof change === "function" ? change(m) : change) } : m)));
      try {
        await streamChat(
          { question: text, collection: collection || undefined, skill: skill || undefined, history },
          {
            onRewrite: (query) => patch({ rewritten: query }),
            onSources: (citations, _requestId, used) => patch({ citations, skill: used, status: "streaming" }),
            onToken: (piece) => patch((m) => ({ text: m.text + piece, status: "streaming" })),
            onDone: (done) => patch({ text: done.answer, refused: done.refused, done, status: "done" }),
          },
          controller.signal,
        );
      } catch (error) {
        if (controller.signal.aborted) {
          patch({ status: "done", stopped: true }); // keep whatever had arrived; Message shows it as stopped
        } else {
          const known = error instanceof ApiError;
          patch({
            status: "error",
            error: {
              message: known ? error.message : `Cannot reach the API at ${API_URL}. Is it running?`,
              requestId: known ? error.requestId : undefined,
            },
          });
        }
      } finally {
        setBusy(false);
        abort.current = null;
      }
    },
    [collection, skill],
  );

  const submit = () => {
    if (busy || !input.trim()) return;
    const question = input;
    setInput("");
    void send(question, messages);
  };

  const retry = (botIndex: number) => {
    const asked = messages[botIndex - 1];
    if (!asked || busy) return;
    void send(asked.text, messages.slice(0, botIndex - 1));
  };

    return (
    <div className={menuOpen ? "shell" : "shell collapsed"}>
      <aside className="sidebar" id="side-panel" aria-hidden={!menuOpen}>
        <h1 className="brand">Documents assistant</h1>
        <div className="side-group">
          <label className="picker">
            Collection
            <select value={collection} onChange={(e) => choose(e.target.value)} disabled={busy || collections.length === 0}>
              {collections.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.name} ({c.documents} docs)
                </option>
              ))}
              {collections.length > 0 && <option value={ALL}>All collections</option>}
            </select>
          </label>
          <button type="button" className="secondary" onClick={() => setUploading((open) => !open)} disabled={busy || !!apiProblem}>
            Upload a document
          </button>
          <button type="button" className="secondary" onClick={() => setManaging((open) => !open)} disabled={busy || !!apiProblem}>
              Manage documents
          </button>
        </div>
        <div className="side-group">
          <label className="picker">
            Skill
            <select
              value={skill}
              onChange={(e) => chooseSkill(e.target.value)}
              onFocus={() => loadSkills(false)}
              disabled={busy}
            >
              <option value={NO_SKILL}>Default (no skill)</option>
              <option value={AUTO}>Auto</option>
              {skills.map((s) => (
                <option key={s.name} value={s.name} title={s.description}>
                  {s.name}
                </option>
              ))}
            </select>
          </label>
          {pickerHint(skill, skills) && <div className="hint">{pickerHint(skill, skills)}</div>}
          {Object.keys(skillErrors).length > 0 && (
            <div className="banner">
              {Object.keys(skillErrors).length} skill(s) could not be loaded:{" "}
              {Object.values(skillErrors).join(" ")}
            </div>
          )}
        </div>
        <Services />
      </aside>
      {menuOpen && <div className="backdrop" onClick={toggleMenu} aria-hidden="true" />}
       <div className="main">
        <div className="topline">
          <button
            type="button"
            className="menu-button"
            onClick={toggleMenu}
            aria-label={menuOpen ? "Hide the side panel" : "Show the side panel"}
            aria-expanded={menuOpen}
            aria-controls="side-panel"
          >
            <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true">
              <path d="M3 5h14M3 10h14M3 15h14" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
            </svg>
          </button>
          {!menuOpen && <span className="topline-title">Documents assistant</span>}
        </div>
        {uploading && (
          <Upload collections={collections} current={collection} onFinished={afterUpload} onClose={() => setUploading(false)} />
        )}
        {managing && (
          <Documents collections={collections} current={collection} onChanged={afterDelete} onClose={() => setManaging(false)} />
        )}
        <main className="thread">
          <div className="thread-inner">
            {apiProblem && <div className="banner">{apiProblem} Start it with <code>uvicorn app.api:app</code>.</div>}
            {messages.length === 0 && (
              <div className="empty">
                <h2>Ask about your documents</h2>
                <p>Answers come only from the selected collection and cite their sources. If the documents do not cover a question, you will be told so.</p>
                <div className="examples">
                  {EXAMPLES.map((example) => (
                    <button key={example} onClick={() => void send(example, messages)} disabled={busy || !collection}>
                      {example}
                    </button>
                  ))}
                </div>
              </div>
            )}
            {messages.map((m, i) => (
              <Message
                key={m.id}
                message={m}
                question={messages[i - 1]?.text}
                onRetry={m.status === "error" && !busy ? () => retry(i) : undefined}
              />
            ))}
            <div ref={bottom} />
          </div>
        </main>

        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault();
            submit();
          }}
        >
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                submit();
              }
            }}
            placeholder="Ask a question…"
            rows={1}
            maxLength={4000}
            aria-label="Question"
          />
          {busy ? (
            <button type="button" className="stop" onClick={() => abort.current?.abort()}>
              Stop
            </button>
          ) : (
            <button type="submit" disabled={!input.trim() || !collection}>
              Send
            </button>
          )}
        </form>
      </div>
    </div>
  );
}