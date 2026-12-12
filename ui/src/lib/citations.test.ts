import { describe, expect, it } from "vitest";
import { buildHistory, findCitation, hideOpenBracket, linkCitations, parseCitation } from "./citations";
import type { ChatMessage, Citation } from "./types";

const block = (index: number, source: string, page: number, page_end: number | null, score = 0.5): Citation => ({
  index, label: `${source}, p. ${page}`, source, page, page_end, heading: null, score, content: "",
});
const blocks = [block(0, "a.pdf", 7, 8, 0.99), block(1, "a.pdf", 1, 2), block(2, "b.pdf", 4, 4)];

describe("parseCitation", () => {
  it("reads single, ranged and packed citations", () => {
    expect(parseCitation("a.pdf, p. 3")).toEqual([{ file: "a.pdf", low: 3, high: 3 }]);
    expect(parseCitation("a.pdf, p. 4-8, p. 2")).toEqual([
      { file: "a.pdf", low: 4, high: 8 },
      { file: "a.pdf", low: 2, high: 2 },
    ]);
    expect(parseCitation("a.pdf, p. 1\u20133, b.pdf, p. 7")).toEqual([
      { file: "a.pdf", low: 1, high: 3 },
      { file: "b.pdf", low: 7, high: 7 },
    ]);
    expect(parseCitation("my, file.pdf, p. 3")).toEqual([{ file: "my, file.pdf", low: 3, high: 3 }]);
  });
  it("rejects brackets that are not citations", () => {
    expect(parseCitation("see below")).toBeNull();
    expect(parseCitation("p. 3")).toBeNull();
    expect(parseCitation("a.pdf")).toBeNull();
  });
});

describe("findCitation", () => {
  it("matches a page inside a merged block, and prefers the exact range", () => {
    expect(findCitation({ file: "a.pdf", low: 8, high: 8 }, blocks)?.index).toBe(0);
    expect(findCitation({ file: "a.pdf", low: 1, high: 2 }, blocks)?.index).toBe(1);
    expect(findCitation({ file: "a.pdf", low: 5, high: 5 }, blocks)).toBeUndefined();
    expect(findCitation({ file: "c.pdf", low: 4, high: 4 }, blocks)).toBeUndefined();
  });
});

describe("linkCitations", () => {
  it("numbers citations in order of first use and reuses numbers", () => {
    const { markdown, order } = linkCitations("A [b.pdf, p. 4]. B [a.pdf, p. 8]. C [b.pdf, p. 4].", blocks);
    expect(markdown).toBe("A [1](#cite-2). B [2](#cite-0). C [1](#cite-2).");
    expect(order).toEqual([2, 0]);
  });
  it("splits a packed bracket into several links", () => {
    expect(linkCitations("X [a.pdf, p. 8, b.pdf, p. 4]", blocks).markdown).toBe("X [1](#cite-0) [2](#cite-2)");
  });
  it("leaves unknown or non-citation brackets alone", () => {
    const text = "Q [a.pdf, p. 99] and [note] and [link](http://x.y)";
    expect(linkCitations(text, blocks)).toEqual({ markdown: text, order: [] });
  });
});

describe("hideOpenBracket", () => {
  it("cuts a citation that is still being written", () => {
    expect(hideOpenBracket("Done [a.pdf, p. 7")).toBe("Done ");
    expect(hideOpenBracket("Done [a.pdf, p. 7]")).toBe("Done [a.pdf, p. 7]");
  });
});

describe("buildHistory", () => {
  const msg = (role: "user" | "assistant", text: string, extra: Partial<ChatMessage> = {}): ChatMessage => ({
    id: text, role, text, status: "done", citations: [], refused: false, stopped: false, ...extra,
  });
  const done = {} as ChatMessage["done"];
  it("keeps only pairs that were answered in full", () => {
    const messages = [
      msg("user", "q1"), msg("assistant", "a1", { done }),
      msg("user", "q2"), msg("assistant", "", { status: "error" }),
      msg("user", "q3"), msg("assistant", "partial", { stopped: true }),
      msg("user", "q4"), msg("assistant", "a4", { done }),
    ];
    expect(buildHistory(messages)).toEqual([
      { role: "user", content: "q1" }, { role: "assistant", content: "a1" },
      { role: "user", content: "q4" }, { role: "assistant", content: "a4" },
    ]);
  });
});