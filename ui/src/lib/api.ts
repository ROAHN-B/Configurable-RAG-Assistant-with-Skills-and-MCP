// Calls to the RAG API (app/api.py).
import { parseSse } from "./sse";
import type { Citation, CollectionInfo, DoneEvent, HistoryMessage, Rating, SkillInfo, SkillUse } from "./types";

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  requestId?: string;
  constructor(message: string, requestId?: string) {
    super(message);
    this.requestId = requestId;
  }
}

async function failure(response: Response): Promise<ApiError> {
  const requestId = response.headers.get("X-Request-ID") ?? undefined;
  try {
    const body = await response.json();
    // FastAPI validation errors put a list in `detail`; our own errors put a string.
    const detail = typeof body.detail === "string" ? body.detail : "The request was not valid.";
    return new ApiError(detail, body.request_id ?? requestId);
  } catch {
    return new ApiError(`The server answered ${response.status}.`, requestId);
  }
}

export async function getCollections(
  signal?: AbortSignal,
): Promise<{ collections: CollectionInfo[]; default: string | null }> {
  const response = await fetch(`${API_URL}/collections`, { signal });
  if (!response.ok) throw await failure(response);
  return response.json();
}

export async function getSkills(signal?: AbortSignal): Promise<{ skills: SkillInfo[]; errors: Record<string, string> }> {
  const response = await fetch(`${API_URL}/skills`, { signal });
  if (!response.ok) throw await failure(response);
  return response.json();
}

export type ChatRequest = {
  question: string;
  collection?: string;
  skill?:string;
  history: HistoryMessage[];

};

export type StreamHandlers = {
  onSources: (citations: Citation[], requestId: string,skill:SkillUse | null) => void;
  onToken: (text: string) => void;
  onDone: (done: DoneEvent) => void;
};

/** Ask a question and report the answer as it arrives. Rejects with ApiError on failure. */
export async function streamChat(
  request: ChatRequest,
  handlers: StreamHandlers,
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_URL}/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
    signal,
  });
  if (!response.ok) throw await failure(response);
  if (!response.body) throw new ApiError("The server sent no answer.");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finished = false;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    const parsed = parseSse(buffer + decoder.decode(value, { stream: true }));
    buffer = parsed.rest;
    for (const { event, data } of parsed.events) {
      const body = data as Record<string, unknown>;
      if (event === "sources") handlers.onSources(body.citations as Citation[], body.request_id as string, (body.skill as SkillUse | null) ?? null);
      else if (event === "token") handlers.onToken(body.text as string);
      else if (event === "done") {
        finished = true;
        handlers.onDone(body as unknown as DoneEvent);
      } else if (event === "error") {
        throw new ApiError(body.message as string, body.request_id as string | undefined);
      }
    }
  }
  if (!finished) throw new ApiError("The connection closed before the answer was finished.");
}


export type FeedbackRequest = {
  request_id: string; // the id of the answer being rated (DoneEvent.request_id)
  rating: Rating;
  comment?: string;
  question?: string;
  answer?: string;
  collection?: string;
  skill?: string;
};

/** Rate an answer. Rating the same request_id again replaces the earlier rating. */
export async function sendFeedback(body: FeedbackRequest, signal?: AbortSignal): Promise<void> {
  const response = await fetch(`${API_URL}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok) throw await failure(response);
}