"use client";

import { useEffect, useRef, useState } from "react";
import { ApiError, API_URL, getIngestJob, startIngest } from "@/lib/api";
import {
  MAX_UPLOAD_MB,
  NEW_COLLECTION,
  SUPPORTED_SUFFIXES,
  outcomeOf,
  pollJob,
  stageLabel,
  validateCollectionName,
  validateFile,
  type Outcome,
} from "@/lib/ingest";
import type { CollectionInfo, IngestJob } from "@/lib/types";

type Props = {
  collections: CollectionInfo[];
  current: string; // the collection selected in the chat, offered as the default target
  onFinished: (collection: string) => void; // called once a file has been processed (or found up to date)
  onClose: () => void;
};

type Phase = "idle" | "uploading" | "processing";

export function Upload({ collections, current, onFinished, onClose }: Props) {
  const names = collections.map((c) => c.name);
  const [file, setFile] = useState<File | null>(null);
  const [target, setTarget] = useState<string>(names.includes(current) ? current : (names[0] ?? NEW_COLLECTION));
  const [newName, setNewName] = useState("");
  const [force, setForce] = useState(false);
  const [phase, setPhase] = useState<Phase>("idle");
  const [job, setJob] = useState<IngestJob | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [outcome, setOutcome] = useState<Outcome | null>(null);
  const abort = useRef<AbortController | null>(null);
  const input = useRef<HTMLInputElement | null>(null);

  useEffect(() => () => abort.current?.abort(), []); // closing the panel stops the polling, not the server job

  const busy = phase !== "idle";
  const destination = target === NEW_COLLECTION ? newName.trim() : target;

  const pick = (chosen: File | null) => {
    setOutcome(null);
    setJob(null);
    setFile(chosen);
    setProblem(chosen ? validateFile(chosen) : null);
  };

  const submit = async () => {
    if (!file || busy) return;
    const fileProblem = validateFile(file);
    const nameProblem = target === NEW_COLLECTION ? validateCollectionName(destination) : null;
    if (fileProblem || nameProblem) {
      setProblem(fileProblem ?? nameProblem);
      return;
    }
    setProblem(null);
    setOutcome(null);
    setJob(null);
    setPhase("uploading");
    const controller = new AbortController();
    abort.current = controller;
    try {
      const queued = await startIngest(file, destination, force, controller.signal);
      setJob(queued);
      setPhase("processing");
      const last = await pollJob(queued.id, { getJob: getIngestJob, onUpdate: setJob, signal: controller.signal });
      const result = outcomeOf(last);
      setOutcome(result);
      if (last.status === "done") {
        onFinished(last.collection);
        setFile(null);
        setForce(false);
        if (input.current) input.current.value = "";
      }
    } catch (error) {
      if (controller.signal.aborted) return;
      setProblem(
        error instanceof ApiError
          ? error.status === 401 || error.status === 403
            ? "The API refused the upload: it needs a token. Set NEXT_PUBLIC_API_TOKEN, or leave API_TOKEN empty for local use."
            : error.message
          : `Cannot reach the API at ${API_URL}. Is it running?`,
      );
    } finally {
      setPhase("idle");
      abort.current = null;
    }
  };

  const percent = job ? Math.round(job.progress * 100) : 0;

  return (
    <section className="upload" aria-label="Upload a document">
      <div className="upload-head">
        <strong>Upload a document</strong>
        <button type="button" className="link" onClick={onClose} disabled={busy}>
          Close
        </button>
      </div>

      <div className="upload-row">
        <label className="picker">
          File
          <input
            ref={input}
            type="file"
            accept={SUPPORTED_SUFFIXES.join(",")}
            disabled={busy}
            onChange={(e) => pick(e.target.files?.[0] ?? null)}
          />
        </label>
      </div>

      <div className="upload-row">
        <label className="picker">
          Into
          <select value={target} onChange={(e) => setTarget(e.target.value)} disabled={busy}>
            {names.map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
            <option value={NEW_COLLECTION}>New collection…</option>
          </select>
        </label>
        {target === NEW_COLLECTION && (
          <input
            type="text"
            className="upload-name"
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            placeholder="new-collection-name"
            aria-label="New collection name"
            maxLength={64}
            disabled={busy}
          />
        )}
        <label className="check">
          <input type="checkbox" checked={force} onChange={(e) => setForce(e.target.checked)} disabled={busy} />
          Process again even if unchanged
        </label>
      </div>

      <div className="upload-row">
        <button type="button" onClick={() => void submit()} disabled={!file || busy || !!validateFile(file)}>
          {phase === "uploading" ? "Uploading…" : phase === "processing" ? "Processing…" : "Upload"}
        </button>
        <span className="muted">
          {SUPPORTED_SUFFIXES.join(", ")} · up to {MAX_UPLOAD_MB} MB
        </span>
      </div>

      {busy && (
        <div className="progress-wrap" aria-live="polite">
          <div
            className="progress"
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={phase === "uploading" ? undefined : percent}
            aria-label="Upload progress"
          >
            <div
              className={phase === "uploading" ? "progress-bar indeterminate" : "progress-bar"}
              style={phase === "uploading" ? undefined : { width: `${percent}%` }}
            />
          </div>
          <div className="progress-label">
            {phase === "uploading" ? "Uploading…" : `${stageLabel(job?.stage ?? "queued")} ${percent}%`}
          </div>
        </div>
      )}

      {problem && (
        <div className="banner" role="alert">
          {problem}
        </div>
      )}
      {outcome && (
        <div className={outcome.kind === "error" ? "banner" : outcome.kind === "info" ? "notice" : "notice ok"} role="status">
          {outcome.text}
        </div>
      )}
    </section>
  );
}