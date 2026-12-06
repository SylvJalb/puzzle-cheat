import type { Candidate, Photo, Reference } from "../types";

export type Progress =
  | { stage: "download"; bytes: number; total: number }
  | { stage: "prepare" }
  | { stage: "match"; current: number; total: number }
  | { stage: "detail" };

export type SearchRequest = { id: number; reference: Reference; cutout: Photo };
export type SearchResult = {
  candidates: Candidate[];
  elapsedMs: number;
  timings: { preparationMs: number; descriptorMs: number; matcherMs: number; focusMs: number };
  cachedViews: number;
  searchedViews: number;
};
export type Failure = "assets" | "runtime" | "timeout" | "cancelled";
export type WorkerReply =
  | { id: number; event: "progress"; progress: Progress }
  | { id: number; event: "result"; result: SearchResult }
  | { id: number; event: "error"; reason: Failure; detail?: string };
