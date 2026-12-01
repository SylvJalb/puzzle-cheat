import type { Point, Raster, Rect, Size } from "../types";

export function referenceRegions(size: Size): Rect[] {
  const whole = { x: 0, y: 0, ...size };
  if (Math.min(size.width, size.height) < 280) return [whole];
  const width = Math.ceil(size.width * 0.58);
  const height = Math.ceil(size.height * 0.58);
  const tiles = [0, size.height - height].flatMap((y) =>
    [0, size.width - width].map((x) => ({ x, y, width, height })),
  );
  return [whole, ...tiles];
}

export function cropRaster(source: Raster, { x, y, width, height }: Rect): Raster {
  if (source.width === width && source.height === height) return source;
  const data = new Uint8ClampedArray(width * height * 4);
  for (let row = 0; row < height; row++) {
    const start = ((y + row) * source.width + x) * 4;
    data.set(source.data.subarray(start, start + width * 4), row * width * 4);
  }
  return { width, height, data };
}

export function pieceView(cutout: Raster) {
  const side = Math.ceil(Math.max(cutout.width, cutout.height) * 1.26);
  const x = Math.floor((side - cutout.width) / 2);
  const y = Math.floor((side - cutout.height) / 2);
  const data = new Uint8ClampedArray(side * side * 4);
  // A neutral matte feeds the descriptor. Alpha remains available to select query points.
  data.fill(128);
  for (let i = 3; i < data.length; i += 4) data[i] = 0;
  for (let row = 0; row < cutout.height; row++) {
    for (let col = 0; col < cutout.width; col++) {
      const source = (row * cutout.width + col) * 4;
      if (cutout.data[source + 3] < 128) continue;
      data.set(cutout.data.subarray(source, source + 4), ((y + row) * side + x + col) * 4);
    }
  }
  return { x, y, image: { width: side, height: side, data } };
}

/** Place points throughout the view, preferring local contrast within each cell. */
export function texturePoints({ data, width, height }: Raster, resolution: number, masked: boolean): Point[] {
  const cols = Math.min(resolution, Math.max(1, Math.floor(width / 4)));
  const rows = Math.min(resolution, Math.max(1, Math.floor(height / 4)));
  const radius = Math.max(1, Math.floor(Math.min(width / cols, height / rows) / 5));
  const points: Point[] = [];

  function difference(a: number, b: number) {
    return Math.abs(data[a] - data[b]) + Math.abs(data[a + 1] - data[b + 1]) + Math.abs(data[a + 2] - data[b + 2]);
  }

  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      let best: Point | undefined;
      let strength = -1;
      const cx = (col + 0.5) * width / cols;
      const cy = (row + 0.5) * height / rows;
      for (const dy of [0, -radius, radius]) {
        for (const dx of [0, -radius, radius]) {
          const x = Math.min(width - 1 - radius, Math.max(radius, Math.floor(cx + dx)));
          const y = Math.min(height - 1 - radius, Math.max(radius, Math.floor(cy + dy)));
          const i = (y * width + x) * 4;
          const xStep = radius * 4, yStep = width * xStep;
          if (masked && [i, i - xStep, i + xStep, i - yStep, i + yStep].some((j) => data[j + 3] < 250)) continue;
          const dxColor = difference(i - xStep, i + xStep);
          const dyColor = difference(i - yStep, i + yStep);
          const score = Math.min(dxColor, dyColor) + 0.2 * (dxColor + dyColor);
          if (score > strength) {
            strength = score;
            best = { x: x + 0.5, y: y + 0.5 };
          }
        }
      }
      if (best) points.push(best);
    }
  }
  return points;
}
