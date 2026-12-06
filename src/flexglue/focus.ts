import type { Pose, Raster } from "../types";

type FocusHint = { pose: Pose; correlation: number };
type SignalImage = { width: number; height: number; colors: Float32Array };
type Template = { x: number[]; y: number[]; colors: Float32Array; energy: number };
// Poses in the reduced reference, with x and y measured from pixel centres.
type Trial = { x: number; y: number; angle: number; side: number; score: number };
const longSide = 320;
const scales = [0.055, 0.070, 0.090, 0.115, 0.145, 0.183, 0.230, 0.290];
const turns = 24;
const coarseGrid = 6;
const zoomStep = 0.090 / 0.115;
const minCorrelation = 0.56;

function pooledSignals(source: Raster, width: number, height: number, masked: boolean): SignalImage {
  const colors = new Float32Array(width * height * 3);
  for (let y = 0; y < height; y++) {
    const top = Math.floor(y * source.height / height);
    const bottom = Math.floor((y + 1) * source.height / height);
    for (let x = 0; x < width; x++) {
      const left = Math.floor(x * source.width / width);
      const right = Math.floor((x + 1) * source.width / width);
      let red = 0, green = 0, blue = 0, count = 0;
      for (let row = top; row < bottom; row++) {
        for (let col = left; col < right; col++) {
          const i = (row * source.width + col) * 4;
          if (masked && source.data[i + 3] < 250) continue;
          red += source.data[i];
          green += source.data[i + 1];
          blue += source.data[i + 2];
          count++;
        }
      }
      const i = (y * width + x) * 3;
      if (count < (right - left) * (bottom - top) * 0.97) {
        colors[i] = NaN;
        continue;
      }
      // Chroma keeps printed colour detail from being drowned out by brightness alone.
      colors[i] = (0.299 * red + 0.587 * green + 0.114 * blue) / count;
      colors[i + 1] = 1.4 * (green - red) / count;
      colors[i + 2] = 1.4 * (blue - (red + green) / 2) / count;
    }
  }
  return { width, height, colors };
}

function printTemplate(piece: Raster, grid: number): Template | null {
  const side = Math.max(piece.width, piece.height);
  const width = Math.min(piece.width, Math.max(1, Math.round(grid * piece.width / side)));
  const height = Math.min(piece.height, Math.max(1, Math.round(grid * piece.height / side)));
  const { colors } = pooledSignals(piece, width, height, true);
  const x: number[] = [], y: number[] = [], values: number[] = [];
  const means = [0, 0, 0];
  for (let row = 0; row < height; row++) {
    for (let col = 0; col < width; col++) {
      const i = (row * width + col) * 3;
      if (!Number.isFinite(colors[i])) continue;
      // Use the centres of the same bins that were averaged above.
      x.push((Math.floor(col * piece.width / width) + Math.floor((col + 1) * piece.width / width) - piece.width) / (2 * side));
      y.push((Math.floor(row * piece.height / height) + Math.floor((row + 1) * piece.height / height) - piece.height) / (2 * side));
      for (let c = 0; c < 3; c++) {
        means[c] += colors[i + c];
        values.push(colors[i + c]);
      }
    }
  }
  if (x.length < 10) return null;
  const centered = Float32Array.from(values, (color, i) => color - means[i % 3] / x.length);
  const energy = centered.reduce((sum, value) => sum + value * value, 0);
  return energy >= x.length * 36 ? { x, y, colors: centered, energy } : null;
}

function offsets(template: Template, side: number, angle: number) {
  const cos = side * Math.cos(angle), sin = side * Math.sin(angle);
  return {
    x: template.x.map((x, i) => cos * x - sin * template.y[i]),
    y: template.y.map((y, i) => sin * template.x[i] + cos * y),
  };
}

/** Zero-mean correlation within the piece. Brightness and per-channel offsets cancel out. */
function compare(template: Template, sampled: Float32Array, cells: Int32Array, origin: number): number {
  let first = 0, second = 0, third = 0, squares = 0, dot = 0;
  for (let i = 0; i < cells.length; i++) {
    const j = origin + cells[i];
    const luma = sampled[j], green = sampled[j + 1], blue = sampled[j + 2];
    first += luma;
    second += green;
    third += blue;
    squares += luma * luma + green * green + blue * blue;
    dot += luma * template.colors[3 * i] + green * template.colors[3 * i + 1] + blue * template.colors[3 * i + 2];
  }
  const energy = squares - (first * first + second * second + third * third) / cells.length;
  return energy < cells.length * 36 || dot <= 0 ? 0 : dot / Math.sqrt(energy * template.energy);
}

function summedColors({ width, height, colors }: SignalImage) {
  const stride = (width + 1) * 3;
  const sums = new Float64Array((height + 1) * stride);
  for (let y = 0; y < height; y++) {
    const line = [0, 0, 0];
    for (let x = 0; x < width; x++) {
      const p = (y * width + x) * 3;
      const q = (y + 1) * stride + (x + 1) * 3;
      for (let c = 0; c < 3; c++) {
        line[c] += colors[p + c];
        sums[q + c] = sums[q + c - stride] + line[c];
      }
    }
  }
  return sums;
}

function boxBlur({ width, height }: SignalImage, sums: Float64Array, radius: number) {
  const colors = new Float32Array(width * height * 3);
  const stride = (width + 1) * 3;
  for (let y = 0; y < height; y++) {
    const top = Math.max(0, y - radius), bottom = Math.min(height, y + radius + 1);
    for (let x = 0; x < width; x++) {
      const left = Math.max(0, x - radius), right = Math.min(width, x + radius + 1);
      const area = (bottom - top) * (right - left);
      const p = (y * width + x) * 3;
      const topLeft = top * stride + left * 3, topRight = top * stride + right * 3;
      const bottomLeft = bottom * stride + left * 3, bottomRight = bottom * stride + right * 3;
      for (let c = 0; c < 3; c++) {
        colors[p + c] = (sums[bottomRight + c] - sums[topRight + c] - sums[bottomLeft + c] + sums[topLeft + c]) / area;
      }
    }
  }
  return colors;
}

function shortlist(reference: SignalImage, template: Template, smooth: boolean) {
  const { width, height } = reference;
  const sums = smooth ? summedColors(reference) : null;
  let previousRadius = 0;
  let filtered = reference.colors;
  const bucketsWide = Math.ceil(width / 14);
  const bucketsHigh = Math.ceil(height / 14);
  const sides = new Set(scales.map((scale) => Math.round(scale * Math.min(width, height))));
  const seeds: Trial[] = [];
  const perScale: Trial[] = [];
  for (const side of sides) {
    if (side < 10) continue;
    // The piece template averages a cell. Match that bandwidth in the reference
    // before comparing at integer offsets, especially for fine print and lettering.
    const radius = Math.max(1, Math.round(side / (2 * coarseGrid + 1)));
    if (sums && radius !== previousRadius) {
      filtered = boxBlur(reference, sums, radius);
      previousRadius = radius;
    }
    const buckets: (Trial | undefined)[] = new Array(bucketsWide * bucketsHigh);
    const stride = Math.max(2, Math.round(side / 10));
    for (let turn = 0; turn < turns; turn++) {
      const angle = turn * (2 * Math.PI / turns) - Math.PI;
      const offset = offsets(template, side, angle);
      const dx = offset.x.map(Math.round), dy = offset.y.map(Math.round);
      const cells = Int32Array.from(dx, (x, i) => 3 * (x + dy[i] * width));
      const left = Math.max(0, -Math.min(...dx)), top = Math.max(0, -Math.min(...dy));
      const right = Math.min(width, width - Math.max(...dx)), bottom = Math.min(height, height - Math.max(...dy));
      for (let y = top; y < bottom; y += stride) {
        for (let x = left; x < right; x += stride) {
          const score = compare(template, filtered, cells, (y * width + x) * 3);
          if (score < 0.48) continue;
          const bin = Math.floor(y / 14) * bucketsWide + Math.floor(x / 14);
          if (score > (buckets[bin]?.score ?? 0)) buckets[bin] = { x, y, angle, side, score };
        }
      }
    }
    const peaks = buckets.filter((bucket): bucket is Trial => bucket !== undefined).sort((a, b) => b.score - a.score);
    seeds.push(...peaks);
    if (smooth) perScale.push(...peaks.slice(0, 18));
  }
  // Reserve some refinements at each scale so a run of strong peaks on one
  // scale cannot exhaust the budget for smaller or larger pieces.
  const leading = seeds.sort((a, b) => b.score - a.score).slice(0, smooth ? 64 : 96);
  if (!smooth) return leading;
  return [...new Set([...leading, ...perScale])];
}

function refine(reference: SignalImage, template: Template, seed: Trial, lower = 8, upper = Number.POSITIVE_INFINITY): Trial {
  const { width, height, colors } = reference;
  const samples = new Float32Array(template.colors.length);
  const cells = Int32Array.from(template.x, (_, i) => i * 3);
  function score(trial: Trial) {
    const offset = offsets(template, trial.side, trial.angle);
    for (let i = 0; i < cells.length; i++) {
      const x = trial.x + offset.x[i], y = trial.y + offset.y[i];
      if (x < 0 || y < 0 || x >= width - 1 || y >= height - 1) return 0;
      const left = Math.floor(x), top = Math.floor(y);
      const u = x - left, v = y - top;
      const start = (top * width + left) * 3;
      for (let c = 0; c < 3; c++) {
        const j = start + c;
        const upper = (1 - u) * colors[j] + u * colors[j + 3];
        const lower = (1 - u) * colors[j + width * 3] + u * colors[j + width * 3 + 3];
        samples[cells[i] + c] = (1 - v) * upper + v * lower;
      }
    }
    return compare(template, samples, cells, 0);
  }
  let best = { ...seed, score: score(seed) };
  for (const step of [2, 1, 0.5]) {
    for (const direction of [-1, 1]) {
      const distance = direction * step;
      const alternatives = [
        { ...best, x: best.x + distance },
        { ...best, y: best.y + distance },
        { ...best, side: best.side + distance },
        { ...best, angle: best.angle + distance * Math.PI / 36 },
      ];
      for (const trial of alternatives) {
        if (trial.side < lower || trial.side > upper) continue;
        const similarity = score(trial);
        if (similarity > best.score) best = { ...trial, score: similarity };
      }
    }
  }
  return best;
}

function peaks(image: SignalImage, coarse: Template, fine: Template, smooth: boolean) {
  const trials = shortlist(image, coarse, smooth).map((seed) => refine(image, fine, seed)).sort((a, b) => b.score - a.score);
  const chosen: Trial[] = [];
  for (const trial of trials) {
    if (trial.score < minCorrelation) break;
    if (chosen.some((other) => Math.hypot(trial.x - other.x, trial.y - other.y) < 0.55 * Math.min(trial.side, other.side))) continue;
    chosen.push(trial);
    if (chosen.length === 3) break;
  }
  return chosen.map((seed) => {
    // Revisit each peak one scale level smaller. A broad patch can explain the same
    // colours while shifting small printed details by several reference pixels.
    const side = seed.side * zoomStep;
    if (side < 10) return seed;
    const shift = Math.round(seed.side / 10);
    let best = seed;
    for (const y of [-shift, 0, shift]) {
      for (const x of [-shift, 0, shift]) {
        const zoom = refine(image, fine, { ...seed, x: seed.x + x, y: seed.y + y, side }, side - 0.8, side + 0.8);
        if (zoom.score > best.score) best = zoom;
      }
    }
    return best;
  }).sort((a, b) => b.score - a.score);
}

/** Shortlist zooms for FlexGlue. No photometric hint is presented to the user on its own. */
export function focusHints(reference: Raster, cutout: Raster): FocusHint[] {
  const sharp = printTemplate(cutout, 8);
  const coarse = printTemplate(cutout, coarseGrid) ?? sharp;
  const fine = printTemplate(cutout, 15);
  if (!coarse || !fine) return [];
  const ratio = Math.min(1, longSide / Math.max(reference.width, reference.height));
  const width = Math.max(1, Math.round(reference.width * ratio)), height = Math.max(1, Math.round(reference.height * ratio));
  const image = pooledSignals(reference, width, height, false);
  const filtered = peaks(image, coarse, fine, true);
  const detailed = sharp && peaks(image, sharp, fine, false)[0];
  // Reserve one verification for the best sharp seed if smoothing changed the
  // scale, orientation or region enough to give FlexGlue a different crop.
  if (detailed && !filtered.some((trial) => {
    const angle = trial.angle - detailed.angle;
    return Math.hypot(trial.x - detailed.x, trial.y - detailed.y) < 1
      && Math.abs(trial.side - detailed.side) < 1
      && Math.abs(Math.atan2(Math.sin(angle), Math.cos(angle))) < Math.PI / 90;
  })) filtered.push(detailed);

  return filtered.map(({ x, y, angle, side, score }) => ({
    pose: {
      x: (x + 0.5) * reference.width / width,
      y: (y + 0.5) * reference.height / height,
      scale: side / ratio / Math.max(cutout.width, cutout.height),
      angle: Math.atan2(Math.sin(angle), Math.cos(angle)),
    },
    correlation: score,
  }));
}
