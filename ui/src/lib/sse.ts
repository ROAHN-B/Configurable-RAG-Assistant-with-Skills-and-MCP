// Parse a server-sent-events stream. The browser's EventSource only supports GET, but the chat
// endpoint is a POST, so the response body is read and parsed by hand.

export type SseEvent = { event: string; data: unknown };

/**
 * Split a text buffer into the complete events it holds and the unfinished remainder.
 * Keep the remainder and put the next chunk of text after it.
 */
export function parseSse(buffer: string): { events: SseEvent[]; rest: string } {
  const blocks = buffer.replace(/\r\n/g, "\n").split("\n\n");
  const rest = blocks.pop() ?? "";
  const events: SseEvent[] = [];
  for (const block of blocks) {
    let event = "message";
    const data: string[] = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
    }
    if (data.length === 0) continue;
    try {
      events.push({ event, data: JSON.parse(data.join("\n")) });
    } catch {
      // a malformed event is skipped rather than breaking the whole stream
    }
  }
  return { events, rest };
}