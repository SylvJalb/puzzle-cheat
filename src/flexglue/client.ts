import type { Photo, Reference } from "../types";
import type { Failure, Progress, SearchRequest, SearchResult, WorkerReply } from "./protocol";

export class SearchError extends Error {
  constructor(readonly reason: Failure, detail?: string) {
    super(detail);
  }
}

export class SearchClient {
  private worker?: Worker;
  private sequence = 0;
  private cancelJob?: (reason: Failure) => void;
  private idle?: ReturnType<typeof setTimeout>;

  run(reference: Reference, cutout: Photo, onProgress: (progress: Progress) => void): Promise<SearchResult> {
    if (this.cancelJob) return Promise.reject(new Error("Une recherche est déjà en cours."));
    clearTimeout(this.idle);
    return new Promise((resolve, reject) => {
      const worker = this.worker ??= new Worker(
        new URL("inference/flexglue-worker.mjs", document.baseURI),
        { type: "module", name: "flexglue" },
      );
      const id = ++this.sequence;
      const timeout = setTimeout(() => this.release("timeout"), 240_000);
      const cleanup = () => {
        clearTimeout(timeout);
        worker.removeEventListener("message", receive);
        worker.removeEventListener("error", failure);
        worker.removeEventListener("messageerror", failure);
        this.cancelJob = undefined;
      };
      const fail = (error: SearchError) => {
        cleanup();
        this.release();
        reject(error);
      };
      function failure(event: Event) {
        const detail = event instanceof ErrorEvent && event.message
          ? event.message
          : `Worker FlexGlue en échec (${event.type}).`;
        fail(new SearchError("runtime", detail));
      }
      const receive = ({ data }: MessageEvent<WorkerReply>) => {
        if (data.id !== id) return;
        if (data.event === "progress") onProgress(data.progress);
        else if (data.event === "error") fail(new SearchError(data.reason, data.detail));
        else {
          cleanup();
          this.idle = setTimeout(() => this.release(), 120_000);
          resolve(data.result);
        }
      };
      this.cancelJob = (reason) => fail(new SearchError(reason));
      worker.addEventListener("message", receive);
      worker.addEventListener("error", failure);
      worker.addEventListener("messageerror", failure);
      try {
        worker.postMessage({ id, reference, cutout } satisfies SearchRequest);
      } catch (error) {
        fail(new SearchError("runtime", error instanceof Error ? error.message : String(error)));
      }
    });
  }

  release(reason: Failure = "cancelled") {
    clearTimeout(this.idle);
    this.worker?.terminate();
    this.worker = undefined;
    this.cancelJob?.(reason);
  }
}
