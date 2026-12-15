import { afterEach, describe, expect, it, vi } from "vitest";
import { sendFeedback } from "./api";
import { feedbackPayload } from "./feedback";
import type { ChatMessage, DoneEvent } from "./types";

const done = (over: Partial<DoneEvent> = {}): DoneEvent => ({
  request_id: "req1",
  answer: "Twenty days [a.pdf, p. 3].",
  refused: false,
  unverified_citations: [],
  timings_ms: { retrieval: 1, generation: 2, total: 3 },
  usage: { prompt_tokens: 10, completion_tokens: 5 },
  cited: [0],
  skill: null,
  skill_auto: false,
  skill_score: null,
  ...over,
});

const message = (over: Partial<ChatMessage> = {}): ChatMessage => ({
  id: "m1", role: "assistant", text: "Twenty days", status: "done", citations: [], refused: false,
  stopped: false, collection: "demo", done: done(), ...over,
});

describe("feedbackPayload", () => {
  it("carries the request id, the question, the answer, the collection and the skill", () => {
    const body = feedbackPayload(message({ done: done({ skill: "precise-answer" }) }), "How many days?", "down", "  wrong page ");
    expect(body).toEqual({
      request_id: "req1",
      rating: "down",
      comment: "wrong page",
      question: "How many days?",
      answer: "Twenty days [a.pdf, p. 3].",
      collection: "demo",
      skill: "precise-answer",
    });
  });

  it("leaves out what is empty", () => {
    const body = feedbackPayload(message({ collection: undefined }), undefined, "up");
    expect(body?.comment).toBeUndefined();
    expect(body?.question).toBeUndefined();
    expect(body?.skill).toBeUndefined();
    expect(body?.collection).toBeUndefined();
  });

  it("has nothing to send for an answer that did not finish", () => {
    expect(feedbackPayload(message({ done: undefined }), "q", "up")).toBeNull();
  });
});

describe("sendFeedback", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("posts the body as JSON to /feedback", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response("{}", { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    await sendFeedback({ request_id: "req1", rating: "up" });
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toMatch(/\/feedback$/);
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body)).toEqual({ request_id: "req1", rating: "up" });
  });

  it("turns a server error into an Error with its message", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: "The database is unavailable." }), { status: 503 })));
    await expect(sendFeedback({ request_id: "x", rating: "down" })).rejects.toThrow("The database is unavailable.");
  });
});