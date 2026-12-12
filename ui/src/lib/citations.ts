import type { ChatMessage, Citation, HistoryMessage } from "./types";

export type Ref = { file: string; low: number; high: number };

const PAGES = /^p\.\s*(\d+)(?:\s*[-\u2013\u2014]\s*(\d+))?$/;

/**
 * Read the inside of one bracket: "a.pdf, p. 3", "a.pdf, p. 4-8, p. 2" or "a.pdf, p. 1, b.pdf, p. 7".
 * Returns null if it is not a citation (for example "[see below]").
 */
export function parseCitation(inner: string): Ref[] | null {
  const refs: Ref[] = [];
  for (const group of inner.split(";")) {
    let file: string | null = null;
    let pending: string[] = [];
    let found = false;
    for (const raw of group.split(",")) {
      const part = raw.trim();
      const pages = PAGES.exec(part);
      if (!pages) {
        pending.push(part);
        continue;
      }
      if (pending.length) {
        file = pending.join(", ");
        pending = [];
      }
      if (!file) return null;
      const low = Number(pages[1]);
      refs.push({ file, low, high: pages[2] ? Number(pages[2]) : low });
      found = true;
    }
    if (!found || pending.length) return null;
  }
  return refs.length ? refs : null;
}

/** The context block a citation points at: same file, and the cited pages fall inside it. */
export function findCitation(ref: Ref, citations: Citation[]): Citation | undefined {
  const span = (c: Citation) => ({ low: c.page ?? -1, high: c.page_end ?? c.page ?? -1 });
  const sameFile = citations.filter((c) => c.source === ref.file && c.page !== null);
  const exact = sameFile.filter((c) => span(c).low === ref.low && span(c).high === ref.high);
  const overlapping = sameFile.filter((c) => span(c).low <= ref.high && span(c).high >= ref.low);
  const pool = exact.length ? exact : overlapping;
  return [...pool].sort((a, b) => b.score - a.score)[0];
}

/**
 * Replace each citation in the answer with a numbered markdown link ("[1](#cite-0)").
 * `order` lists the cited blocks by number: order[0] is source number 1.
 * Brackets that are not citations, or that point at nothing retrieved, are left as written.
 */
export function linkCitations(
  text: string,
  citations: Citation[],
): { markdown: string; order: number[] } {
  const order: number[] = [];
  const markdown = text.replace(/\[([^[\]]+)\]/g, (whole, inner: string) => {
    const refs = parseCitation(inner);
    if (!refs) return whole;
    const blocks = refs.map((ref) => findCitation(ref, citations));
    if (blocks.some((block) => block === undefined)) return whole;
    return (blocks as Citation[])
      .map((block) => {
        let n = order.indexOf(block.index);
        if (n < 0) n = order.push(block.index) - 1;
        return `[${n + 1}](#cite-${block.index})`;
      })
      .join(" ");
  });
  return { markdown, order };
}

/** While the answer is still streaming, hide a half-written "[file.pdf, p. 7" at the end. */
export function hideOpenBracket(text: string): string {
  return text.replace(/\[[^\]]*$/, "");
}

/** The earlier turns to send with a question: only pairs that were answered in full. */
export function buildHistory(messages: ChatMessage[], limit = 10): HistoryMessage[] {
  const out: HistoryMessage[] = [];
  messages.forEach((m, i) => {
    if (m.role === "assistant" && m.done && !m.stopped) {
      const asked = messages[i - 1];
      if (asked?.role === "user") out.push({ role: "user", content: asked.text }, { role: "assistant", content: m.text });
    }
  });
  return out.slice(-limit);
}