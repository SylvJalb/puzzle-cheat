import assert from "node:assert/strict";
import { test } from "node:test";
import { segmentPiece } from "../../src/segmentation";
import type { Raster } from "../../src/types";

const width = 100;
const height = 80;
function raster(foreground: (x: number, y: number) => boolean): Raster {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const shade = Math.round(x / 8 + y / 12);
      data.set(foreground(x, y) ? [38, 95, 116, 255] : [215 + shade, 214 + shade, 209 + shade, 255], 4 * (y * width + x));
    }
  }
  return { width, height, data };
}

test("détoure une seule pièce et préserve ses zones imprimées de la couleur du fond", () => {
  const result = segmentPiece(raster((x, y) =>
    ((x >= 25 && x < 75 && y >= 25 && y < 59) || (x >= 45 && x < 55 && y >= 18 && y < 25))
    && !(x >= 40 && x < 47 && y >= 37 && y < 42),
  ));
  assert.ok(result);
  assert.deepEqual(result.bounds, { x: 23, y: 16, width: 54, height: 45 });
  const alpha = (x: number, y: number) => result.cutout.data[4 * ((y - 16) * 54 + x - 23) + 3];
  assert.equal(alpha(23, 16), 0);
  assert.equal(alpha(49, 18), 255);
  assert.equal(alpha(42, 40), 255);
});

test("rejette le fond seul, deux pièces de taille comparable et une pièce coupée", () => {
  assert.equal(segmentPiece(raster(() => false)), null);
  assert.equal(segmentPiece(raster((x, y) => y > 24 && y < 54 && ((x > 12 && x < 38) || (x > 62 && x < 88)))), null);
  assert.equal(segmentPiece(raster((x, y) => x < 48 && y > 20 && y < 50)), null);
});
