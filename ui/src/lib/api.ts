// Calls to the RAG API (app/api.py).
import { parseSse } from "./sse";
import type { Citation, CollectionInfo, DoneEvent, HistoryMessage, IngestJob, Rating, ServiceInfo, SkillInfo, SkillUse, DocumentInfo } from "./types";

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  requestId?: string;
  status?: number;
  constructor(message: string, requestId?: string, status?: number) {
    super(message);
    this.requestId = requestId;
    this.status=status;
  }
}

async function failure(response: Response): Promise<ApiError> {
  const requestId = response.headers.get("X-Request-ID") ?? undefined;
  try {
    const body = await response.json();
    const detail = typeof body.detail === "string" ? body.detail : "The request was not valid.";
    return new ApiError(detail, body.request_id ?? requestId, response.status);
  } catch {
    return new ApiError(`The server answered ${response.status}.`, requestId, response.status);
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
  onRewrite?: (query: string) => void;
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
      else if (event ==="rewrite") handlers.onRewrite?.(body.query as string);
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


const TOKEN = process.env.NEXT_PUBLIC_API_TOKEN;
const authHeaders = (): Record<string, string> => (TOKEN ? { Authorization: `Bearer ${TOKEN}` } : {});

/** Upload one file. Resolves with the queued job; follow it with getIngestJob. */
export async function startIngest(
  file: File,
  collection: string,
  force: boolean,
  signal?: AbortSignal,
): Promise<IngestJob> {
  const form = new FormData();
  form.append("file", file);
  form.append("collection", collection);
  form.append("force", String(force));
  const response = await fetch(`${API_URL}/ingest`, { method: "POST", headers: authHeaders(), body: form, signal });
  if (!response.ok) throw await failure(response);
  return response.json();
}

export async function getIngestJob(id: string, signal?: AbortSignal): Promise<IngestJob> {
  const response = await fetch(`${API_URL}/ingest/${encodeURIComponent(id)}`, { headers: authHeaders(), signal });
  if (!response.ok) throw await failure(response);
  return response.json();
}

export async function getServices(signal?: AbortSignal): Promise<{ enabled: boolean; services: ServiceInfo[] }> {
  const response = await fetch(`${API_URL}/services`, { headers: authHeaders(), signal });
  if (!response.ok) throw await failure(response);
  return response.json();
}

export async function controlService(name: string, action: "start" | "stop"): Promise<ServiceInfo> {
  const response = await fetch(`${API_URL}/services/${encodeURIComponent(name)}/${action}`, {
    method: "POST",
    headers: authHeaders(),
  });
  if (!response.ok) throw await failure(response);
  return response.json();
}

export async function getDocuments(collection: string, signal?: AbortSignal): Promise<DocumentInfo[]> {
  const response = await fetch(`${API_URL}/documents?collection=${encodeURIComponent(collection)}`, {
    headers: authHeaders(),
    signal,
  });
  if (!response.ok) throw await failure(response);
  return (await response.json()).documents;
}

export async function deleteDocument(collection: string, source: string): Promise<void> {
  const query = `collection=${encodeURIComponent(collection)}&source=${encodeURIComponent(source)}`;
  const response = await fetch(`${API_URL}/documents?${query}`, { method: "DELETE", headers: authHeaders() });
  if (!response.ok) throw await failure(response);
}