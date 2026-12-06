import assert from "node:assert/strict";
import { test } from "node:test";
import { focusHints } from "../../src/flexglue/focus";
import { focusedReference } from "../../src/flexglue/focus-view";
import { pieceView } from "../../src/flexglue/views";
import type { Raster } from "../../src/types";

function raster(width: number, height: number, color: (x: number, y: number) => [number, number, number, number]): Raster {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) data.set(color(x, y), (y * width + x) * 4);
  }
  return { width, height, data };
}

test("la recherche ciblée retrouve un petit motif tourné à travers le masque et un changement de lumière", () => {
  const piece = raster(100, 84, (x, y) => {
    const masked = x < 12 || x > 90 || y < 9 || y > 74 || (x > 64 && y < 29);
    if (masked) return [255, 255, 255, 0];
    if (Math.hypot(x - 64, y - 53) < 14) return [39, 150, 128, 255];
    if (x + 0.5 * y < 51 || (x > 69 && y > 62)) return [182, 146, 115, 255];
    if (y - x * 0.28 < 18) return [98, 116, 154, 255];
    return [56 + Math.floor(x / 8), 63, 66, 255];
  });
  const expected = { x: 247.5, y: 198.5, angle: -0.83, scale: 0.30 };
  const reference = raster(480, 360, (x, y) => {
    const cos = Math.cos(expected.angle);
    const sin = Math.sin(expected.angle);
    const dx = (x + 0.5 - expected.x) / expected.scale;
    const dy = (y + 0.5 - expected.y) / expected.scale;
    const px = Math.floor(piece.width / 2 + dx * cos + dy * sin);
    const py = Math.floor(piece.height / 2 - dx * sin + dy * cos);
    const cell = (py * piece.width + px) * 4;
    if (px >= 0 && py >= 0 && px < piece.width && py < piece.height && piece.data[cell + 3] === 255) {
      return [piece.data[cell] * 0.85 + 14, piece.data[cell + 1] * 0.85 + 17, piece.data[cell + 2] * 0.85 + 11, 255];
    }
    const plain = 46 + ((x * 19 + y * 17 + x * y) % 38);
    return [plain, plain + 4, plain, 255];
  });
  const hints = focusHints(reference, piece);
  assert.ok(hints.length >= 1 && hints.length <= 4);
  const { pose } = hints[0];
  assert.ok(Math.hypot(pose.x - expected.x, pose.y - expected.y) < 4, JSON.stringify(hints));
  assert.ok(Math.abs(pose.angle - expected.angle) < 0.22, JSON.stringify(hints));
  assert.ok(Math.abs(pose.scale - expected.scale) < 0.05, JSON.stringify(hints));
});

test("une pièce sans variation exploitable ne déclenche aucune comparaison ciblée", () => {
  const piece = raster(70, 50, (x) => [82, 82, 82, x > 5 ? 255 : 0]);
  const reference = raster(280, 220, (x, y) => [x % 97, y % 121, 127, 255]);
  assert.deepEqual(focusHints(reference, piece), []);
});

test("la vue détaillée conserve le centre du détourage et échantillonne les centres de pixels", () => {
  const piece = raster(101, 57, () => [15, 25, 30, 255]);
  const reference = raster(200, 200, (x, y) => [x, y, 42, 255]);
  const pose = { x: 100.5, y: 90.5, scale: 0.75, angle: Math.PI / 2 };
  const { image, project } = focusedReference(reference, pieceView(piece), piece, pose);
  assert.deepEqual(project({ x: 95.25, y: 95.25 }), { x: pose.x, y: pose.y });
  assert.deepEqual(project({ x: 96.5, y: 96.5 }), { x: 99.875, y: 91.125 });
  const pixel = (96 * image.width + 96) * 4;
  assert.deepEqual([...image.data.subarray(pixel, pixel + 4)], [99, 91, 42, 255]);
});
