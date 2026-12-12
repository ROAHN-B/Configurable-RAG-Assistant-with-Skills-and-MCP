import { describe, expect, it } from "vitest";
import { parseSse } from "./sse";

describe("parseSse", () => {
  it("returns complete events and keeps the unfinished tail", () => {
    const { events, rest } = parseSse('event: token\ndata: {"text":"Hi"}\n\nevent: token\ndata: {"te');
    expect(events).toEqual([{ event: "token", data: { text: "Hi" } }]);
    expect(rest).toBe('event: token\ndata: {"te');
  });

  it("works when an event arrives in pieces", () => {
    let buffer = "";
    const seen: unknown[] = [];
    for (const piece of ["event: done\nda", 'ta: {"ok":tr', "ue}\n", "\n"]) {
      const parsed = parseSse(buffer + piece);
      seen.push(...parsed.events);
      buffer = parsed.rest;
    }
    expect(seen).toEqual([{ event: "done", data: { ok: true } }]);
    expect(buffer).toBe("");
  });

  it("handles Windows line endings and skips malformed events", () => {
    const { events } = parseSse('event: a\r\ndata: {"x":1}\r\n\r\nevent: b\r\ndata: not json\r\n\r\n');
    expect(events).toEqual([{ event: "a", data: { x: 1 } }]);
  });

  it("keeps text with newlines and unicode intact", () => {
    const { events } = parseSse('event: token\ndata: {"text":"a\\nb \u2194"}\n\n');
    expect(events[0].data).toEqual({ text: "a\nb \u2194" });
  });
});