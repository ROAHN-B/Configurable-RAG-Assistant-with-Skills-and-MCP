"use client";

import { useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkMath from "remark-math";
import "katex/dist/katex.min.css";
import "katex/contrib/mhchem";
import { normalizeMath } from "@/lib/math";
import { hideOpenBracket, linkCitations } from "@/lib/citations";
import type { ChatMessage, Citation, SkillUse } from "@/lib/types";
import { describeSkill } from  "@/lib/skills";
import { Feedback } from "./Feedback";
import {  searchedFor } from "@/lib/rewrite"


function SourceCard({
  number,
  citation,
  open,
  onToggle,
  anchor,
}: {
  number?: number;
  citation: Citation;
  open: boolean;
  onToggle: () => void;
  anchor: string;
}) {
  return (
    <div className={`source${open ? " open" : ""}`} id={anchor}>
      <button className="source-head" onClick={onToggle} aria-expanded={open}>
        {number !== undefined && <span className="source-number">{number}</span>}
        <span className="source-label">{citation.label}</span>
        {citation.heading && <span className="source-heading">{citation.heading}</span>}
        <span className="source-score" title="relevance to the question">
          {Math.round(citation.score * 100)}%
        </span>
      </button>
      {open && <pre className="source-text">{citation.content}</pre>}
    </div>
  );
}

function skillOf(message: ChatMessage): SkillUse | null {
  if (message.done) {
    return message.done.skill
      ? { name: message.done.skill, auto: message.done.skill_auto, score: message.done.skill_score }
      : null;
  }
  return message.skill ?? null;
}

function SearchedFor({ message, question }: { message: ChatMessage; question?: string }) {
  const used = searchedFor(message, question);
  return used ? (
    <div className="searched-for" title="Your follow-up was rewritten into a standalone question for the search">
      Searched for: <q>{used}</q>
    </div>
  ) : null;
}

function SkillTag({ message }: { message: ChatMessage }) {
  const text = describeSkill(skillOf(message), Boolean(message.autoSkill));
  return text ? <div className="skill-tag">{text}</div> : null;
}

export function Message({ message,question, onRetry }: { message: ChatMessage; question? : string; onRetry?: () => void }) {
  const [expanded, setExpanded] = useState<Set<number>>(new Set());
  const [showOthers, setShowOthers] = useState(false);

  if (message.role === "user") {
    return <div className="message user">{message.text}</div>;
  }

  const toggle = (index: number) =>
    setExpanded((previous) => {
      const next = new Set(previous);
      if (!next.delete(index)) next.add(index);
      return next;
    });

  const openSource = (index: number) => {
    setExpanded((previous) => new Set(previous).add(index));
    setTimeout(() => document.getElementById(`${message.id}-src-${index}`)?.scrollIntoView({ block: "nearest", behavior: "smooth" }), 0);
  };

  if (message.status === "error") {
    return (
      <div className="message assistant error">
        <strong>Something went wrong.</strong> {message.error?.message}
        {message.error?.requestId && <div className="meta">request {message.error.requestId}</div>}
        {onRetry && (
          <button className="link-button" onClick={onRetry}>
            Try again
          </button>
        )}
      </div>
    );
  }

  if (message.stopped && !message.text) {
    return <div className="message assistant pending">Stopped.</div>;
  }

  if (message.status === "retrieving") {
    return <div className="message assistant pending">Searching the documents…</div>;
  }

  if (message.refused) {
    return (
      <div className="message assistant refusal">
        <SkillTag message={message}/>
        <SearchedFor message={message} question={question}/ >
        <strong>Not found in the documents.</strong>
        <div className="meta">I only answer from the documents in this collection, and nothing relevant turned up.</div>
        {message.done && <Footer message={message} question={question} />}
      </div>
    );
  }

  const streaming = message.status === "streaming";
  const visible = streaming ? hideOpenBracket(message.text) : message.text;
  const { markdown, order } = linkCitations(normalizeMath(visible), message.citations);
  const byIndex = new Map(message.citations.map((c) => [c.index, c]));
  const citedIndexes = [...order, ...(message.done?.cited ?? []).filter((i) => !order.includes(i))];
  const others = message.citations.filter((c) => !citedIndexes.includes(c.index));

  return (
    <div className="message assistant">
      <SkillTag message={message}/>
      <div className="answer">
        <ReactMarkdown
          remarkPlugins={[remarkMath]}
          rehypePlugins={[[rehypeKatex, { throwOnError: false, strict: "ignore" }]]}
          components={{
            a({ href, children }) {
              if (href?.startsWith("#cite-")) {
                return (
                  <button className="cite" onClick={() => openSource(Number(href.slice(6)))}>
                    {children}
                  </button>
                );
              }
              return (
                <a href={href} target="_blank" rel="noreferrer">
                  {children}
                </a>
              );
            },
          }}
        >
          {markdown}
        </ReactMarkdown>
        {streaming && <span className="cursor" />}
      </div>

      {message.stopped && <div className="meta">Stopped before the answer was finished.</div>}

      {citedIndexes.length > 0 && (
        <div className="sources">
          <div className="sources-title">Sources</div>
          {citedIndexes.map((index, n) => {
            const citation = byIndex.get(index);
            return (
              citation && (
                <SourceCard
                  key={index}
                  number={n + 1}
                  citation={citation}
                  open={expanded.has(index)}
                  onToggle={() => toggle(index)}
                  anchor={`${message.id}-src-${index}`}
                />
              )
            );
          })}
        </div>
      )}

      {message.done && others.length > 0 && (
        <div className="sources others">
          <button className="link-button" onClick={() => setShowOthers((v) => !v)}>
            {showOthers ? "Hide other sources" : `Also retrieved (${others.length})`}
          </button>
          {showOthers &&
            others.map((citation) => (
              <SourceCard
                key={citation.index}
                citation={citation}
                open={expanded.has(citation.index)}
                onToggle={() => toggle(citation.index)}
                anchor={`${message.id}-src-${citation.index}`}
              />
            ))}
        </div>
      )}

      {message.done && message.done.unverified_citations.length > 0 && (
        <div className="warning">
          The answer cites {message.done.unverified_citations.join("; ")}, which was not among the retrieved sources.
        </div>
      )}
      {message.done && <Footer message={message}  question={question}/>}
    </div>
  );
}

function Footer({ message, question }: { message: ChatMessage; question?: string }) {
  const done = message.done;
  if (!done) return null;
  return (
    <>
      {done.cached && (
        <div className="cache-badge" title="Reused from an earlier, very similar question. The model was not called.">
          ⚡ Cached answer
          {done.cache_similarity != null && ` · ${Math.round(done.cache_similarity * 100)}% match`}
        </div>
      )}
      <div className="meta">
        {(done.timings_ms.total / 1000).toFixed(1)} s ·{" "}
        {done.cached ? "no new tokens" : `${done.usage.prompt_tokens.toLocaleString()} prompt tokens`} ·
        request {done.request_id}
      </div>
      <Feedback message={message} question={question} />
    </>
  );
}