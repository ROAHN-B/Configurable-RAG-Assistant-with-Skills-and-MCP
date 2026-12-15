"use client";

import { useEffect, useState } from "react";
import { sendFeedback } from "@/lib/api";
import { feedbackPayload } from "@/lib/feedback";
import type { ChatMessage, Rating } from "@/lib/types";


/** Thumbs up / down under a finished answer. A thumbs down also offers an optional comment. */
export function Feedback({ message, question }: { message: ChatMessage; question?: string }) {
  const [rating, setRating] = useState<Rating | null>(null);
  const [comment, setComment] = useState("");
  const [saving, setSaving] = useState(false);
    const [note, setNote] = useState<{ text: string; error: boolean } | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  // The pop-up disappears by itself after three seconds.
  useEffect(() => {
    if (!toast) return;
    const timer = setTimeout(() => setToast(null), 3000);
    return () => clearTimeout(timer);
  }, [toast]);

  /** Returns true when the feedback was stored. */
  async function save(next: Rating, withComment = ""): Promise<boolean> {
    const payload = feedbackPayload(message, question, next, withComment);
    if (!payload) return false;
    setSaving(true);
    setNote(null);
    try {
      await sendFeedback(payload);
      setRating(next);
      setNote({ text: "Thanks, saved.", error: false });
      return true;
    } catch (error) {
      setNote({ text: `Could not save: ${error instanceof Error ? error.message : "unknown error"}`, error: true });
      return false;
    } finally {
      setSaving(false);
    }
  }
  return (
    <>
      <div className="feedback">
        <button
          className="thumb"
          aria-label="Good answer"
          aria-pressed={rating === "up"}
          disabled={saving}
          onClick={() => rating !== "up" && void save("up")}
        >
          👍
        </button>
        <button
          className="thumb"
          aria-label="Bad answer"
          aria-pressed={rating === "down"}
          disabled={saving}
          onClick={() => rating !== "down" && void save("down")}
        >
          👎
        </button>
        {note && <span className={note.error ? "feedback-error" : "feedback-note"}>{note.text}</span>}
      </div>
      {rating === "down" && (
        <form
          className="feedback-comment"
          onSubmit={async (event) => {
            event.preventDefault();
            if (await save("down", comment)) {
              setComment("");
              setToast("Comment sent");
            }
          }}
        >
          <input
            value={comment}
            onChange={(event) => setComment(event.target.value)}
            placeholder="What was wrong? (optional)"
            maxLength={2000}
            aria-label="What was wrong with the answer"
          />
          <button type="submit" className="link-button" disabled={saving || !comment.trim()}>
            Send
          </button>
        </form>
      )}
      {toast && (
        <div className="toast" role="status">
          {toast}
        </div>
      )}
    </>
  );
}