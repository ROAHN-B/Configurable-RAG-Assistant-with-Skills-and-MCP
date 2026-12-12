export type Citation = {
  index: number; // position in the list of blocks given to the model
  label: string; // what the answer writes in brackets, e.g. "file.pdf, p. 7-8"
  source: string;
  page: number | null;
  page_end: number | null;
  heading: string | null;
  score: number;        // relevance of this block to the question
  content: string;      // the text the model was shown
};

export type DoneEvent = {
  request_id: string;
  answer: string;
  refused: boolean;
  unverified_citations: string[];       // cited labels that were never retrieved
  timings_ms: { retrieval: number; generation: number; total: number };
  usage: { prompt_tokens: number; completion_tokens: number };
  cited: number[];      // indexes of the blocks the answer actually cites
};

export type CollectionInfo = {
  name: string;
  documents: number;
  chunks: number;
  last_ingested: string | null;
};

export type HistoryMessage = { role: "user" | "assistant"; content: string };

// One message on screen.
export type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  text: string;
  // user: always "done". assistant: retrieving (waiting for sources) -> streaming -> done | error
  status: "retrieving" | "streaming" | "done" | "error";
  citations: Citation[];
  refused: boolean;
  stopped: boolean; // the user pressed Stop before the answer finished
  done?: DoneEvent; // present once the server finished the answer
  error?: { message: string; requestId?: string };
};