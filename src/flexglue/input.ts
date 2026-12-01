import type { Point, Raster } from "../types";

export const inputSide = 512;

/** Bilinear sampling in pixel-centre coordinates, matching align_corners=False. */
export function descriptorInput(source: Raster, side = inputSide): Float32Array<ArrayBuffer> {
  const { width, height, data } = source;
  const plane = side * side;
  const rgb = new Float32Array(3 * plane);
  for (let y = 0; y < side; y++) {
    const py = Math.max(0, Math.min(height - 1, (y + 0.5) * height / side - 0.5));
    const top = Math.floor(py);
    const bottom = Math.min(height - 1, top + 1);
    const dy = py - top;
    for (let x = 0; x < side; x++) {
      const px = Math.max(0, Math.min(width - 1, (x + 0.5) * width / side - 0.5));
      const left = Math.floor(px);
      const right = Math.min(width - 1, left + 1);
      const dx = px - left;
      const ul = 4 * (top * width + left);
      const ur = 4 * (top * width + right);
      const ll = 4 * (bottom * width + left);
      const lr = 4 * (bottom * width + right);
      for (let c = 0; c < 3; c++) {
        const upper = data[ul + c] * (1 - dx) + data[ur + c] * dx;
        const lower = data[ll + c] * (1 - dx) + data[lr + c] * dx;
        rgb[c * plane + y * side + x] = (upper * (1 - dy) + lower * dy) / 255;
      }
    }
  }
  return rgb;
}

export function pointInput(points: Point[]): Float32Array<ArrayBuffer> {
  const coordinates = new Float32Array(points.length * 2);
  points.forEach(({ x, y }, i) => {
    coordinates[2 * i] = x;
    coordinates[2 * i + 1] = y;
  });
  return coordinates;
}
