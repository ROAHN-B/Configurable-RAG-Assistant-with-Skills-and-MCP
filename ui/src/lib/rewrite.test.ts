import { describe, expect, it } from "vitest";
import { searchedFor } from "./rewrite";
import type { ChatMessage, DoneEvent } from "./types";

const message = (change: Partial<ChatMessage> = {}): ChatMessage => ({
  id: "m1", role: "assistant", text: "", status: "streaming", citations: [], refused: false, stopped: false, ...change,
});
const done = (rewritten: string | null) => ({ rewritten_question: rewritten }) as DoneEvent;

describe("searchedFor", () => {
  it("is null when the question was not rewritten", () => {
    expect(searchedFor(message())).toBeNull();
    expect(searchedFor(message({ done: done(null) }))).toBeNull();
  });
  it("uses the streamed query while the answer is still arriving", () => {
    expect(searchedFor(message({ rewritten: "How long is the notice period for managers?" }))).toBe(
      "How long is the notice period for managers?",
    );
  });
  it("uses the final value once the answer is done", () => {
    expect(searchedFor(message({ rewritten: "old", done: done("final") }))).toBe("final");
  });
  it("shows nothing when the rewrite equals the question", () => {
    expect(searchedFor(message({ rewritten: "Why is it slow?" }), " why is it slow? ")).toBeNull();
  });
});