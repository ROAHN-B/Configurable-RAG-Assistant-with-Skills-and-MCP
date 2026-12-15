import type { FeedbackRequest } from "./api";
import type { ChatMessage, Rating } from "./types";

/** The feedback for one finished answer, or null when it has no request id to attach it to. */
export function feedbackPayload(
  message: ChatMessage,
  question: string | undefined,
  rating: Rating,
  comment = "",
): FeedbackRequest | null {
  const done = message.done;
  if (!done) return null;
  return {
    request_id: done.request_id,
    rating,
    comment: comment.trim() || undefined,
    question: question || undefined,
    answer: done.answer || undefined,
    collection: message.collection,
    skill: done.skill ?? undefined,
  };
}