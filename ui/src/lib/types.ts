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
  skill: string | null; // the skill that shaped the answer, if any
  skill_auto: boolean; // it was picked automatically
  skill_score: number | null; // how well it matched, when picked automatically
  rewritten_question? : string | null;
  cached?: boolean;                 // the answer was reused from the semantic cache
  cache_similarity?: number | null;
};

export type CollectionInfo = {
  name: string;
  documents: number;
  chunks: number;
  last_ingested: string | null;
};

// A skill as listed by GET /skills.
export type SkillInfo = {
  name: string;
  description: string;
  collection: string | null;
  top_k: number | null;
  output_format: string | null;
};

// Which skill answered one question.
export type SkillUse = { name: string; auto: boolean; score: number | null };

export type Rating = "up" | "down"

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
  skill?:SkillUse | null;
  autoSkill?: boolean;
  collection?: string;
  rewritten?: string;
  stopped: boolean; // the user pressed Stop before the answer finished
  done?: DoneEvent; // present once the server finished the answer
  error?: { message: string; requestId?: string };
};

// One upload, as returned by POST /ingest and GET /ingest/{id}.
export type IngestJob = {
  id: string;
  filename: string;
  collection: string;
  status: "queued" | "running" | "done" | "failed";
  stage: string; // queued, reading, parsing, chunking, embedding, saving, done or failed
  progress: number; // 0 to 1
  result: { status: "added" | "updated" | "skipped"; chunks: number } | null;
  error: string | null;
};

// One switchable process, as returned by GET /services.
export type ServiceState = "stopped" | "starting" | "running" | "failed";
export type ServiceInfo = {
  name: "mcp" | "inspector";
  label: string;
  state: ServiceState;
  running: boolean;
  pid: number | null;
  url: string | null;
  error: string | null;
  log: string[];
};

export type DocumentInfo = {
  source: string;
  ingested_at: string;
  chunks: number;
};