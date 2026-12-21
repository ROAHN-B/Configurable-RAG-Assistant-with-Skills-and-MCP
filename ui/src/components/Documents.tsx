"use client";

import { useEffect, useState } from "react";
import { ApiError, API_URL, deleteDocument, getDocuments } from "@/lib/api";
import type { CollectionInfo, DocumentInfo } from "@/lib/types";

type Props = {
  collections: CollectionInfo[];
  current: string; // the collection selected in the chat, offered as the default
  onChanged: () => void; // called after a deletion so the collection list can refresh
  onClose: () => void;
};

function describe(error: unknown): string {
  if (error instanceof ApiError) {
    return error.status === 401 || error.status === 403
      ? "The API refused the request: it needs a token. Set NEXT_PUBLIC_API_TOKEN, or leave API_TOKEN empty for local use."
      : error.message;
  }
  return `Cannot reach the API at ${API_URL}. Is it running?`;
}

export function Documents({ collections, current, onChanged, onClose }: Props) {
  const names = collections.map((c) => c.name);
  const [target, setTarget] = useState<string>(names.includes(current) ? current : (names[0] ?? ""));
  const [documents, setDocuments] = useState<DocumentInfo[] | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [removing, setRemoving] = useState<string | null>(null);
  const [done, setDone] = useState<string | null>(null);

  // The collection may disappear after its last document is deleted.
  const chosen = names.includes(target) ? target : (names[0] ?? "");

  const [reload, setReload] = useState(0); // bump to read the list again

  useEffect(() => {
    if (!chosen) return;
    const controller = new AbortController();
    getDocuments(chosen, controller.signal)
      .then((list) => {
        setDocuments(list);
        setProblem(null);
      })
      .catch((error) => {
        if (!controller.signal.aborted) setProblem(describe(error));
      });
    return () => controller.abort();
  }, [chosen, reload]);

  const remove = async (source: string) => {
    if (removing) return;
    const ok = window.confirm(
      `Delete "${source}" from "${chosen}"?\n\nIts text is removed from search and cannot be undone. You can upload the file again later.`,
    );
    if (!ok) return;
    setRemoving(source);
    setDone(null);
    try {
      await deleteDocument(chosen, source);
      setDone(`Deleted ${source}.`);
      setProblem(null);
      setReload((n) => n + 1);
      onChanged();
    } catch (error) {
      setProblem(describe(error));
    } finally {
      setRemoving(null);
    }
  };

  return (
    <section className="upload" aria-label="Manage documents">
      <div className="upload-head">
        <strong>Manage documents</strong>
        <button type="button" className="link" onClick={onClose} disabled={!!removing}>
          Close
        </button>
      </div>

      <div className="upload-row">
        <label className="picker">
          Collection
          <select
            value={chosen}
            onChange={(e) => {
              setTarget(e.target.value);
              setDocuments(null);
              setDone(null);
            }}
            disabled={!!removing || names.length === 0}
          >
            {names.map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </select>
        </label>
      </div>

      {names.length === 0 && <div className="notice">No documents yet. Upload one first.</div>}
      {documents && documents.length === 0 && names.length > 0 && <div className="notice">This collection is empty.</div>}

      {documents && documents.length > 0 && (
        <ul className="doc-list">
          {documents.map((d) => (
            <li key={d.source}>
              <div className="doc-name" title={d.source}>
                {d.source}
              </div>
              <div className="muted">
                {d.chunks} chunks · {new Date(d.ingested_at).toLocaleDateString()}
              </div>
              <button type="button" className="danger" onClick={() => void remove(d.source)} disabled={!!removing}>
                {removing === d.source ? "Deleting…" : "Delete"}
              </button>
            </li>
          ))}
        </ul>
      )}

      {problem && (
        <div className="banner" role="alert">
          {problem}
        </div>
      )}
      {done && (
        <div className="notice ok" role="status">
          {done}
        </div>
      )}
    </section>
  );
}