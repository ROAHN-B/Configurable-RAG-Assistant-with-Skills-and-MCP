import type { ChatMessage } from "./types";

/** The query actually searched, or null when it was the question as typed. */
export function searchedFor(message: ChatMessage, question?: string): string | null {
  const used = message.done?.rewritten_question ?? message.rewritten ?? null;
  if (!used) return null;
  if (question && used.trim().toLowerCase() === question.trim().toLowerCase()) return null; // nothing to show
  return used;
}