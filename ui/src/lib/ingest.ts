// Pure helpers for the upload panel: checks before sending, labels while waiting, and polling.
import type { IngestJob } from "./types";

// Keep in step with SUPPORTED_SUFFIXES in app/parsing.py.
export const SUPPORTED_SUFFIXES = [".pdf", ".docx", ".md", ".markdown", ".html", ".htm", ".txt"];
export const MAX_UPLOAD_MB = Number(process.env.NEXT_PUBLIC_MAX_UPLOAD_MB) || 50; // same default as the API
export const NEW_COLLECTION = "__new__"; // the picker value that means "type a new name"

// Same rule as COLLECTION_NAME in app/api.py.
const COLLECTION_NAME = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/;

export function suffixOf(filename: string): string {
  const dot = filename.lastIndexOf(".");
  return dot <= 0 ? "" : filename.slice(dot).toLowerCase();
}

/** A message when the file should not be sent, otherwise null. */
export function validateFile(file: { name: string; size: number }, maxMb = MAX_UPLOAD_MB): string | null {
  if (!SUPPORTED_SUFFIXES.includes(suffixOf(file.name))) {
    const type = suffixOf(file.name) || "without an extension";
    return `Files ${type.startsWith(".") ? `of type '${type}'` : type} are not supported. Use ${SUPPORTED_SUFFIXES.join(", ")}.`;
  }
  if (file.size === 0) return "The file is empty.";
  if (file.size > maxMb * 1024 * 1024) {
    return `The file is ${(file.size / 1024 / 1024).toFixed(1)} MB, over the ${maxMb} MB limit.`;
  }
  return null;
}

/** A message when the collection name is not allowed, otherwise null. */
export function validateCollectionName(name: string): string | null {
  if (!name.trim()) return "Enter a name for the new collection.";
  if (!COLLECTION_NAME.test(name)) {
    return "Collection names use letters, digits, '-', '_' or '.', start with a letter or digit, and have at most 64 characters.";
  }
  return null;
}

const STAGE_LABELS: Record<string, string> = {
  queued: "Waiting in the queue…",
  reading: "Reading the file…",
  parsing: "Parsing…",
  chunking: "Chunking…",
  embedding: "Embedding…",
  saving: "Saving…",
  done: "Done",
  failed: "Failed",
};

export function stageLabel(stage: string): string {
  return STAGE_LABELS[stage] ?? `${stage}…`;
}

export type Outcome = { kind: "success" | "info" | "error"; text: string };

/** What to tell the person once a job has ended. Null while it is still running. */
export function outcomeOf(job: IngestJob): Outcome | null {
  if (job.status === "failed") {
    return { kind: "error", text: `Could not process ${job.filename}: ${job.error ?? "unknown error"}` };
  }
  if (job.status !== "done") return null;
  const chunks = job.result?.chunks ?? 0;
  switch (job.result?.status) {
    case "skipped":
      return {
        kind: "info",
        text: `${job.filename} is already up to date in '${job.collection}', so nothing was changed. Tick "Process again" to rebuild it anyway.`,
      };
    case "updated":
      return { kind: "success", text: `${job.filename} changed, so it was replaced in '${job.collection}' (${chunks} chunks).` };
    default:
      return { kind: "success", text: `${job.filename} was added to '${job.collection}' (${chunks} chunks).` };
  }
}

export type Poll = {
  getJob: (id: string, signal?: AbortSignal) => Promise<IngestJob>;
  onUpdate: (job: IngestJob) => void;
  signal?: AbortSignal;
  intervalMs?: number;
  maxFailures?: number; // consecutive network errors tolerated before giving up
  sleep?: (ms: number) => Promise<void>;
};

const wait = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

/**
 * Ask for the job until it is done or failed. A job the server no longer knows (a 404, for example after a
 * restart) rejects at once; a dropped connection is retried a few times before giving up.
 */
export async function pollJob(id: string, options: Poll): Promise<IngestJob> {
  const { getJob, onUpdate, signal, intervalMs = 700, maxFailures = 4, sleep = wait } = options;
  let failures = 0;
  for (;;) {
    if (signal?.aborted) throw new DOMException("Polling stopped", "AbortError");
    try {
      const job = await getJob(id, signal);
      failures = 0;
      onUpdate(job);
      if (job.status === "done" || job.status === "failed") return job;
    } catch (error) {
      if (signal?.aborted) throw error;
      if ((error as { status?: number }).status !== undefined || ++failures > maxFailures) throw error;
    }
    await sleep(intervalMs);
  }
}