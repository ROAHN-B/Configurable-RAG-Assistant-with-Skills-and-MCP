import { describe, expect, it, vi } from "vitest";
import { outcomeOf, pollJob, stageLabel, validateCollectionName, validateFile } from "./ingest";
import type { IngestJob } from "./types";

const job = (change: Partial<IngestJob> = {}): IngestJob => ({
  id: "j1", filename: "a.pdf", collection: "demo", status: "running", stage: "parsing",
  progress: 0.2, result: null, error: null, ...change,
});

describe("validateFile", () => {
  it("accepts a supported file, whatever the case", () => {
    expect(validateFile({ name: "Report.PDF", size: 1000 })).toBeNull();
  });
  it("rejects an unsupported type", () => {
    expect(validateFile({ name: "photo.png", size: 1000 })).toMatch(/'\.png'.*not supported/);
  });
  it("rejects a file with no extension", () => {
    expect(validateFile({ name: "README", size: 10 })).toMatch(/not supported/);
  });
  it("rejects an empty file", () => {
    expect(validateFile({ name: "a.txt", size: 0 })).toBe("The file is empty.");
  });
  it("rejects a file over the limit, and allows one exactly at it", () => {
    expect(validateFile({ name: "a.pdf", size: 3 * 1024 * 1024 }, 2)).toMatch(/3\.0 MB, over the 2 MB limit/);
    expect(validateFile({ name: "a.pdf", size: 2 * 1024 * 1024 }, 2)).toBeNull();
  });
});

describe("validateCollectionName", () => {
  it.each(["demo", "demo-semantic", "v1.2_x", "9lives"])("accepts %s", (n) => expect(validateCollectionName(n)).toBeNull());
  it.each(["", "  ", "-bad", "has space", "a/b", "x".repeat(65)])("rejects %j", (n) =>
    expect(validateCollectionName(n)).not.toBeNull());
});

describe("stageLabel", () => {
  it("names the stages and tolerates a new one", () => {
    expect(stageLabel("parsing")).toBe("Parsing…");
    expect(stageLabel("embedding")).toBe("Embedding…");
    expect(stageLabel("ocr")).toBe("ocr…");
  });
});

describe("outcomeOf", () => {
  it("is null while running", () => expect(outcomeOf(job())).toBeNull());
  it("reports a failure with the server's reason", () => {
    expect(outcomeOf(job({ status: "failed", error: "Docling crashed" }))).toEqual({
      kind: "error", text: "Could not process a.pdf: Docling crashed",
    });
  });
  it("says so when the file is already up to date", () => {
    const o = outcomeOf(job({ status: "done", result: { status: "skipped", chunks: 0 } }));
    expect(o?.kind).toBe("info");
    expect(o?.text).toMatch(/already up to date/);
  });
  it("tells added from updated", () => {
    expect(outcomeOf(job({ status: "done", result: { status: "added", chunks: 12 } }))?.text).toMatch(/added.*12 chunks/);
    expect(outcomeOf(job({ status: "done", result: { status: "updated", chunks: 9 } }))?.text).toMatch(/replaced.*9 chunks/);
  });
});

describe("pollJob", () => {
  const noWait = () => Promise.resolve();

  it("reports each update and stops at done", async () => {
    const steps = [job(), job({ stage: "embedding", progress: 0.7 }), job({ status: "done", stage: "done", progress: 1 })];
    const getJob = vi.fn(async () => steps.shift()!);
    const seen: string[] = [];
    const last = await pollJob("j1", { getJob, onUpdate: (j) => seen.push(j.stage), sleep: noWait });
    expect(seen).toEqual(["parsing", "embedding", "done"]);
    expect(last.status).toBe("done");
  });

  it("stops at failed", async () => {
    const getJob = vi.fn(async () => job({ status: "failed", stage: "failed", error: "x" }));
    expect((await pollJob("j1", { getJob, onUpdate: () => {}, sleep: noWait })).status).toBe("failed");
    expect(getJob).toHaveBeenCalledTimes(1);
  });

  it("retries a dropped connection, then succeeds", async () => {
    const getJob = vi.fn()
      .mockRejectedValueOnce(new TypeError("network"))
      .mockResolvedValueOnce(job({ status: "done", stage: "done" }));
    expect((await pollJob("j1", { getJob, onUpdate: () => {}, sleep: noWait })).status).toBe("done");
  });

  it("gives up after too many dropped connections", async () => {
    const getJob = vi.fn().mockRejectedValue(new TypeError("network"));
    await expect(pollJob("j1", { getJob, onUpdate: () => {}, sleep: noWait, maxFailures: 2 })).rejects.toThrow("network");
    expect(getJob).toHaveBeenCalledTimes(3);
  });

  it("does not retry an answer from the server (such as 404)", async () => {
    const err = Object.assign(new Error("No upload"), { status: 404 });
    const getJob = vi.fn().mockRejectedValue(err);
    await expect(pollJob("j1", { getJob, onUpdate: () => {}, sleep: noWait })).rejects.toThrow("No upload");
    expect(getJob).toHaveBeenCalledTimes(1);
  });

  it("stops when aborted", async () => {
    const controller = new AbortController();
    controller.abort();
    await expect(pollJob("j1", { getJob: vi.fn(), onUpdate: () => {}, signal: controller.signal, sleep: noWait })).rejects.toThrow();
  });
});