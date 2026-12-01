import "fake-indexeddb/auto";
import assert from "node:assert/strict";
import { test } from "node:test";
import { createPuzzleStore, PuzzleChanged } from "../../src/storage";
import type { Placement, Reference } from "../../src/types";

const image = new Blob(["image"], { type: "image/png" });
const first: Reference = { id: "first", image, width: 300, height: 200 };
const second: Reference = { ...first, id: "second" };
const piece: Placement = { id: "one", image, width: 70, height: 80, pose: { x: 12, y: 21, angle: 0.4, scale: 0.5 } };

test("restaure la référence, les blobs et les poses depuis une autre connexion", async () => {
  const store = createPuzzleStore("restore");
  assert.equal(await store.restore(), null);
  await store.replace(first, null);
  await store.confirm(first.id, piece);
  const restored = await createPuzzleStore("restore").restore();
  assert.equal(await restored?.reference.image.text(), "image");
  assert.deepEqual(restored?.placements[0], piece);
});

test("remplace atomiquement et ignore les confirmations d’une ancienne référence", async () => {
  const store = createPuzzleStore("replace");
  await store.replace(first, null);
  await store.confirm(first.id, piece);
  await assert.rejects(store.replace(second, "wrong-id"), PuzzleChanged);
  await assert.rejects(store.confirm(second.id, piece), PuzzleChanged);
  assert.deepEqual(await store.restore(), { reference: first, placements: [piece] });
  await store.replace(second, first.id);
  assert.deepEqual(await store.restore(), { reference: second, placements: [] });
  await assert.rejects(store.confirm(first.id, piece), PuzzleChanged);
});

test("deux écritures concurrentes ne perdent pas les pièces confirmées", async () => {
  const store = createPuzzleStore("concurrent");
  await store.replace(first, null);
  await Promise.all([store.confirm(first.id, piece), store.confirm(first.id, { ...piece, id: "two" })]);
  await assert.rejects(store.confirm(first.id, piece));
  assert.deepEqual((await store.restore())?.placements.map(({ id }) => id), ["one", "two"]);
});
