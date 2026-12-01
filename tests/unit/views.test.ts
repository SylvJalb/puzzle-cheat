import assert from "node:assert/strict";
import { test } from "node:test";
import { descriptorInput, inputSide } from "../../src/flexglue/input";
import { pieceView, referenceRegions, texturePoints } from "../../src/flexglue/views";
import type { Raster } from "../../src/types";

test("redimensionne en RVB planaire entre les centres de pixels", () => {
  const image = { width: 2, height: 1, data: new Uint8ClampedArray([0, 60, 200, 255, 255, 60, 0, 255]) };
  const data = descriptorInput(image);
  assert.equal(data[0], 0);
  assert.equal(data[inputSide - 1], 1);
  assert.ok(Math.abs(data[255] - (0.5 - 1 / 512)) < 0.00001);
  assert.ok(Math.abs(data[inputSide ** 2] - 60 / 255) < 0.00001);
});

test("couvre toute la référence avec des tuiles chevauchantes aux offsets entiers", () => {
  const size = { width: 1001, height: 703 };
  const [whole, ...tiles] = referenceRegions(size);
  assert.deepEqual(whole, { x: 0, y: 0, ...size });
  assert.equal(tiles.length, 4);
  assert.equal(tiles[0].x, 0);
  assert.equal(tiles[0].y, 0);
  assert.equal(tiles[3].x + tiles[3].width, size.width);
  assert.equal(tiles[3].y + tiles[3].height, size.height);
  assert.ok(tiles[0].width > tiles[3].x && tiles[0].height > tiles[3].y);
});

test("conserve un offset exact du détourage et ne sélectionne aucun point sur la transparence", () => {
  const width = 60, height = 50;
  const image: Raster = { width, height, data: new Uint8ClampedArray(width * height * 4) };
  for (let y = 10; y < 40; y++) {
    for (let x = 12; x < 42; x++) image.data.set([x * 4, 140, y * 5, 255], (y * width + x) * 4);
  }
  const view = pieceView(image);
  const points = texturePoints(view.image, 13, true);
  assert.ok(points.length > 10);
  for (const point of points) {
    const x = point.x - view.x;
    const y = point.y - view.y;
    assert.equal(x % 1, 0.5);
    assert.equal(y % 1, 0.5);
    assert.equal(image.data[(Math.floor(y) * width + Math.floor(x)) * 4 + 3], 255);
  }
});
