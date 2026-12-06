import type { Placement, Reference } from "./types";

export type Puzzle = { reference: Reference; placements: Placement[] };
export class PuzzleChanged extends Error {}

// Keep the deployed database key so the rename still opens puzzles saved on this origin.
export function createPuzzleStore(name = "puzzle-cheat") {
  async function open(): Promise<IDBDatabase> {
    return await new Promise((resolve, reject) => {
      const request = indexedDB.open(name, 1);
      request.onupgradeneeded = () => {
        request.result.createObjectStore("puzzle");
        request.result.createObjectStore("pieces", { keyPath: "id" });
      };
      request.onerror = () => reject(request.error);
      request.onsuccess = () => {
        const db = request.result;
        db.onversionchange = () => db.close();
        resolve(db);
      };
    });
  }

  async function transaction<T>(
    mode: IDBTransactionMode, work: (txn: IDBTransaction, abort: (error: unknown) => void) => () => T,
  ): Promise<T> {
    const db = await open();
    try {
      return await new Promise((resolve, reject) => {
        const txn = db.transaction(["puzzle", "pieces"], mode);
        let failure: unknown;
        const abort = (error: unknown) => {
          failure = error;
          txn.abort();
        };
        txn.onabort = () => reject(failure ?? txn.error);
        const read = work(txn, abort);
        txn.oncomplete = () => resolve(read());
      });
    } finally {
      db.close();
    }
  }

  function write(expectedId: string | null, update: (puzzle: IDBObjectStore, pieces: IDBObjectStore) => void) {
    return transaction("readwrite", (txn, abort) => {
      const puzzle = txn.objectStore("puzzle");
      const request = puzzle.get("active");
      request.onsuccess = () => {
        const reference: Reference | undefined = request.result;
        if ((reference?.id ?? null) !== expectedId) {
          abort(new PuzzleChanged("Le puzzle a changé dans un autre onglet."));
          return;
        }
        try {
          update(puzzle, txn.objectStore("pieces"));
        } catch (error) {
          abort(error);
        }
      };
      return () => undefined;
    });
  }

  return {
    restore: () => transaction<Puzzle | null>("readonly", (txn) => {
      const reference = txn.objectStore("puzzle").get("active");
      const placements = txn.objectStore("pieces").getAll();
      return () => reference.result ? { reference: reference.result, placements: placements.result } : null;
    }),
    replace: (reference: Reference, expectedId: string | null) => write(expectedId, (puzzle, pieces) => {
      puzzle.put(reference, "active");
      pieces.clear();
    }),
    confirm: (referenceId: string, placement: Placement) => write(referenceId, (_puzzle, pieces) => {
      pieces.add(placement);
    }),
  };
}
