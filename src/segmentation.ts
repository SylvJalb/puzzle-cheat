import type { Raster, Rect } from "./types";

function squaredDistance(data: Uint8ClampedArray, pixel: number, color: number[]) {
  const i = pixel * 4;
  return (data[i] - color[0]) ** 2 + (data[i + 1] - color[1]) ** 2 + (data[i + 2] - color[2]) ** 2;
}

function borderModel({ width, height, data }: Raster) {
  const edge: number[] = [];
  const step = Math.max(1, Math.floor(Math.min(width, height) / 160));
  const inset = Math.max(1, Math.floor(Math.min(width, height) * 0.025));
  for (const row of [0, inset, height - 1 - inset, height - 1]) {
    for (let x = 0; x < width; x += step) edge.push(row * width + x);
  }
  for (const col of [0, inset, width - 1 - inset, width - 1]) {
    for (let y = 0; y < height; y += step) edge.push(y * width + col);
  }
  const color = [0, 1, 2].map((channel) => {
    const ordered = edge.map((pixel) => data[pixel * 4 + channel]).sort((a, b) => a - b);
    return ordered[Math.floor(ordered.length / 2)];
  });
  const spread = edge.map((pixel) => squaredDistance(data, pixel, color)).sort((a, b) => a - b);
  const p90 = Math.sqrt(spread[Math.floor(0.90 * spread.length)]);
  return { color, threshold: Math.max(32, p90 + 18), p90 };
}

function flood(
  labels: Int32Array, width: number, height: number, start: number, from: number, to: number, queue: Int32Array,
) {
  let count = 0;
  function visit(index: number) {
    if (labels[index] !== from) return;
    labels[index] = to;
    queue[count++] = index;
  }
  visit(start);
  for (let i = 0; i < count; i++) {
    const index = queue[i];
    if (index % width > 0) visit(index - 1);
    if (index % width < width - 1) visit(index + 1);
    if (index >= width) visit(index - width);
    if (index < (height - 1) * width) visit(index + width);
  }
  return count;
}

export type Segmentation = { bounds: Rect; cutout: Raster };

export function segmentPiece(image: Raster): Segmentation | null {
  const { width, height, data } = image;
  if (width < 16 || height < 16) return null;
  const { color, threshold, p90 } = borderModel(image);
  if (p90 > 60) return null;

  const area = width * height;
  const labels = new Int32Array(area);
  const queue = new Int32Array(area);
  for (let i = 0; i < area; i++) {
    if (data[i * 4 + 3] > 127 && squaredDistance(data, i, color) > threshold ** 2) labels[i] = -1;
  }
  let largest = { label: 0, count: 0 };
  let runnerUp = 0;
  for (let i = 0, label = 1; i < area; i++) {
    if (labels[i] !== -1) continue;
    const count = flood(labels, width, height, i, -1, label, queue);
    if (count > largest.count) {
      runnerUp = largest.count;
      largest = { label, count };
    } else {
      runnerUp = Math.max(runnerUp, count);
    }
    label++;
  }
  if (largest.count < area * 0.016 || largest.count > area * 0.80 || runnerUp > largest.count * 0.23) return null;

  let left = width, top = height, right = 0, bottom = 0;
  for (let i = 0; i < area; i++) {
    if (labels[i] !== largest.label) continue;
    const x = i % width, y = Math.floor(i / width);
    left = Math.min(left, x);
    top = Math.min(top, y);
    right = Math.max(right, x);
    bottom = Math.max(bottom, y);
  }
  const padding = 2;
  if (left < padding || top < padding || right >= width - padding || bottom >= height - padding) return null;
  const bounds = {
    x: left - padding, y: top - padding,
    width: right - left + 1 + 2 * padding, height: bottom - top + 1 + 2 * padding,
  };
  if (largest.count < bounds.width * bounds.height * 0.28) return null;

  const cropArea = bounds.width * bounds.height;
  const crop = new Int32Array(cropArea);
  const pixels = new Uint8ClampedArray(cropArea * 4);
  for (let i = 0; i < cropArea; i++) {
    const source = (bounds.y + Math.floor(i / bounds.width)) * width + bounds.x + i % bounds.width;
    crop[i] = Number(labels[source] === largest.label);
    pixels.set(data.subarray(source * 4, source * 4 + 4), i * 4);
  }
  // Enclosed regions belong to the cardboard even if their print matches the background.
  flood(crop, bounds.width, bounds.height, 0, 0, -1, queue);
  for (let i = 0; i < cropArea; i++) pixels[4 * i + 3] = crop[i] < 0 ? 0 : 255;
  return { bounds, cutout: { width: bounds.width, height: bounds.height, data: pixels } };
}
