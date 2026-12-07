import type { Candidate, Point, Pose, Proposal, Raster, Size } from "./types";

export type Correspondence = { source: Point; target: Point; score: number };
type Transform = { a: number; b: number; tx: number; ty: number };
type Extent = { left: number; right: number; top: number; bottom: number };
type Fit = { candidate: Candidate; inliers: Correspondence[] };
const minInliers = 6;
export const broadSupport = 12;
export const maxProposals = 8;

function project({ a, b, tx, ty }: Transform, { x, y }: Point): Point {
  return { x: a * x - b * y + tx, y: b * x + a * y + ty };
}

function poseOf(t: Transform, piece: Size): Pose {
  return {
    ...project(t, { x: piece.width / 2, y: piece.height / 2 }),
    scale: Math.hypot(t.a, t.b),
    angle: Math.atan2(t.b, t.a),
  };
}

function transformAt(pose: Pose, piece: Size): Transform {
  const a = pose.scale * Math.cos(pose.angle), b = pose.scale * Math.sin(pose.angle);
  return { a, b, tx: pose.x - a * piece.width / 2 + b * piece.height / 2, ty: pose.y - b * piece.width / 2 - a * piece.height / 2 };
}

function withinReference(t: Transform, piece: Size, reference: Size, mask?: Extent) {
  const pose = poseOf(t, piece);
  const side = pose.scale * Math.max(piece.width, piece.height);
  if (side < 12 || side > 0.58 * Math.max(reference.width, reference.height)) return false;
  if (pose.x < 0 || pose.y < 0 || pose.x > reference.width || pose.y > reference.height) return false;
  const margin = 0.12 * side;
  if (mask) {
    return t.tx + mask.left >= -margin && t.ty + mask.top >= -margin
      && t.tx + mask.right <= reference.width + margin && t.ty + mask.bottom <= reference.height + margin;
  }
  for (const x of [0, piece.width]) {
    for (const y of [0, piece.height]) {
      const p = project(t, { x, y });
      if (p.x < -margin || p.y < -margin || p.x > reference.width + margin || p.y > reference.height + margin) return false;
    }
  }
  return true;
}

function maskExtent({ width, height, data }: Raster, { a, b }: Transform): Extent | null {
  const linear = { a, b, tx: 0, ty: 0 };
  const extent = { left: Infinity, right: -Infinity, top: Infinity, bottom: -Infinity };
  for (let row = 0; row < height; row++) {
    const alpha = row * width * 4 + 3;
    let first = 0;
    while (first < width && data[alpha + first * 4] < 128) first++;
    if (first === width) continue;
    let last = width - 1;
    while (last > first && data[alpha + last * 4] < 128) last--;
    // Both projected coordinates are linear along a row, so its extrema
    // are at the first and last visible pixels.
    for (const col of [first, last]) {
      const { x, y } = project(linear, { x: col + 0.5, y: row + 0.5 });
      extent.left = Math.min(extent.left, x);
      extent.right = Math.max(extent.right, x);
      extent.top = Math.min(extent.top, y);
      extent.bottom = Math.max(extent.bottom, y);
    }
  }
  return Number.isFinite(extent.left) ? extent : null;
}

function fromPair(first: Correspondence, second: Correspondence, minBaseline2: number): Transform | null {
  const dx = second.source.x - first.source.x;
  const dy = second.source.y - first.source.y;
  const u = second.target.x - first.target.x;
  const v = second.target.y - first.target.y;
  const norm = dx * dx + dy * dy;
  if (norm < minBaseline2) return null;
  const a = (u * dx + v * dy) / norm;
  const b = (v * dx - u * dy) / norm;
  return {
    a, b,
    tx: first.target.x - a * first.source.x + b * first.source.y,
    ty: first.target.y - b * first.source.x - a * first.source.y,
  };
}

function refine(matches: Correspondence[], piece: Size, minimumSpread = 0.007): Transform | null {
  let x = 0, y = 0, u = 0, v = 0;
  for (const { source, target } of matches) {
    x += source.x;
    y += source.y;
    u += target.x;
    v += target.y;
  }
  x /= matches.length;
  y /= matches.length;
  u /= matches.length;
  v /= matches.length;

  let xx = 0, yy = 0, xy = 0, a = 0, b = 0;
  for (const { source, target } of matches) {
    const dx = source.x - x;
    const dy = source.y - y;
    const du = target.x - u;
    const dv = target.y - v;
    xx += dx * dx;
    yy += dy * dy;
    xy += dx * dy;
    a += dx * du + dy * dv;
    b += dx * dv - dy * du;
  }
  const norm = xx + yy;
  // Require two-dimensional support across the piece, including on narrow crops.
  const nx = xx / (piece.width ** 2 * matches.length);
  const ny = yy / (piece.height ** 2 * matches.length);
  const nxy = xy / (piece.width * piece.height * matches.length);
  if (nx < minimumSpread || ny < minimumSpread || nx * ny - nxy ** 2 < 0.04 * (nx + ny) ** 2) return null;
  a /= norm;
  b /= norm;
  return { a, b, tx: u - a * x + b * y, ty: v - b * x - a * y };
}

function support(t: Transform, matches: Correspondence[], piece: Size) {
  const size = Math.hypot(t.a, t.b) * Math.max(piece.width, piece.height);
  const tolerance = Math.min(8, Math.max(1.75, size * 0.095));
  const seenSource = new Set<string>();
  const seenTarget = new Set<string>();
  const inliers: Correspondence[] = [];
  let error = 0;
  let weight = 0;
  for (const match of matches) {
    const { source, target, score } = match;
    const p = project(t, source);
    const squared = (p.x - target.x) ** 2 + (p.y - target.y) ** 2;
    if (squared > tolerance ** 2) continue;
    const sourceKey = `${source.x},${source.y}`;
    const targetKey = `${target.x},${target.y}`;
    if (seenSource.has(sourceKey) || seenTarget.has(targetKey)) continue;
    seenSource.add(sourceKey);
    seenTarget.add(targetKey);
    inliers.push(match);
    error += squared;
    weight += score;
  }
  const rmse = Math.sqrt(error / inliers.length);
  return { inliers, rmse, quality: weight / (1 + rmse / tolerance) };
}

function bestFit(matches: Correspondence[], piece: Size, reference: Size): Fit | null {
  let best: Fit | null = null;
  const minBaseline2 = (Math.min(piece.width, piece.height) * 0.2) ** 2;
  const minimum = Math.max(minInliers, Math.ceil(matches.length * 0.10));
  function evaluate(i: number, j: number) {
    const estimate = fromPair(matches[i], matches[j], minBaseline2);
    if (!estimate || !withinReference(estimate, piece, reference)) return;
    const { inliers } = support(estimate, matches, piece);
    if (inliers.length < minimum) return;
    const transform = refine(inliers, piece);
    if (!transform || !withinReference(transform, piece, reference)) return;
    const result = support(transform, matches, piece);
    if (result.inliers.length < minimum || !refine(result.inliers, piece)) return;
    if (!best || result.quality > best.candidate.quality) {
      best = { inliers: result.inliers, candidate: {
        pose: poseOf(transform, piece), inliers: result.inliers.length, rmse: result.rmse, quality: result.quality,
      } };
    }
  }

  const leading = Math.min(matches.length, matches.length <= 56 ? 56 : 18);
  for (let i = 0; i < leading; i++) {
    for (let j = i + 1; j < leading; j++) evaluate(i, j);
  }
  if (matches.length > leading) {
    let seed = 2171;
    function sample() {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return Math.floor((seed / 2 ** 32) * matches.length);
    }
    for (let i = 0; i < 1450; i++) evaluate(sample(), sample());
  }
  return best;
}

function compareFits(a: Candidate, b: Candidate) {
  return b.quality - a.quality || b.inliers - a.inliers || a.rmse - b.rmse;
}

function distinctPoses<T extends { pose: Pose }>(ordered: T[], piece: Size, limit: number): T[] {
  const selected: T[] = [];
  for (const candidate of ordered) {
    const pose = candidate.pose;
    const duplicate = selected.some(({ pose: other }) => {
      const side = Math.max(piece.width, piece.height) * Math.max(pose.scale, other.scale);
      const angle = Math.atan2(Math.sin(pose.angle - other.angle), Math.cos(pose.angle - other.angle));
      return Math.hypot(pose.x - other.x, pose.y - other.y) < Math.max(2, 0.27 * side)
        && Math.abs(angle) < Math.PI / 7 && Math.abs(Math.log(pose.scale / other.scale)) < 0.32;
    });
    if (!duplicate) selected.push(candidate);
    if (selected.length === limit) break;
  }
  return selected;
}

export function rankCandidates(candidates: Candidate[], piece: Size): Candidate[] {
  return distinctPoses([...candidates].sort(compareFits), piece, 3);
}

export function rankProposals(
  broad: Candidate[], detailed: Candidate[], hints: { pose: Pose; correlation: number }[], piece: Raster, reference: Size,
): Proposal[] {
  const geometry = [
    ...broad.map((fit) => ({ ...fit, uncertain: fit.inliers < broadSupport, source: "geometry" as const })),
    ...detailed.map((fit) => ({ ...fit, uncertain: false, source: "geometry" as const })),
  ];
  const qualityFloor = 0.60 * Math.max(0, ...geometry.filter(({ uncertain }) => !uncertain).map(({ quality }) => quality));
  for (const fit of geometry) fit.uncertain ||= fit.quality < qualityFloor;
  geometry.sort((a, b) => Number(a.uncertain) - Number(b.uncertain) || compareFits(a, b));

  const visual = hints.filter(({ pose }) => {
    const transform = transformAt(pose, piece);
    const extent = maskExtent(piece, transform);
    return extent && withinReference(transform, piece, reference, extent);
  }).sort((a, b) => b.correlation - a.correlation);

  return distinctPoses<Proposal>([
    ...geometry,
    ...visual.map((hint) => ({ ...hint, source: "visual" as const, uncertain: true as const })),
  ], piece, maxProposals);
}

function sortedMatches(matches: Correspondence[]) {
  return matches.filter(({ score, source, target }) =>
    score > 0 && [score, source.x, source.y, target.x, target.y].every(Number.isFinite),
  ).sort((a, b) => b.score - a.score);
}

/** With scale and rotation already seeded, FlexGlue points need only support a local translation. */
export function confirmPose(pose: Pose, matches: Correspondence[], piece: Raster, reference: Size): Candidate | null {
  const ordered = sortedMatches(matches);
  if (ordered.length < 5) return null;
  const base = transformAt(pose, piece);
  const extent = maskExtent(piece, base);
  if (!extent || !withinReference(base, piece, reference, extent)) return null;
  const minimum = Math.max(5, Math.ceil(ordered.length * 0.25));
  const drift = Math.max(2, 0.14 * pose.scale * Math.max(piece.width, piece.height));
  let best: Candidate | null = null;

  for (const { source, target } of ordered) {
    const prediction = project(base, source);
    const dx = target.x - prediction.x, dy = target.y - prediction.y;
    if (Math.hypot(dx, dy) > drift) continue;
    const estimate = { ...base, tx: base.tx + dx, ty: base.ty + dy };
    const { inliers } = support(estimate, ordered, piece);
    if (inliers.length < minimum) continue;
    let x = 0, y = 0, weight = 0;
    for (const match of inliers) {
      const expected = project(base, match.source);
      x += (match.target.x - expected.x) * match.score;
      y += (match.target.y - expected.y) * match.score;
      weight += match.score;
    }
    if (Math.hypot(x, y) > drift * weight) continue;
    const transform = { ...base, tx: base.tx + x / weight, ty: base.ty + y / weight };
    if (!withinReference(transform, piece, reference, extent)) continue;
    const final = support(transform, ordered, piece);
    if (final.inliers.length < minimum || final.quality < 0.55 || !refine(final.inliers, piece, 0.0025)) continue;
    if (!best || final.quality > best.quality) {
      best = { pose: poseOf(transform, piece), inliers: final.inliers.length, rmse: final.rmse, quality: final.quality };
    }
  }
  return best;
}

export function fitCandidates(matches: Correspondence[], piece: Size, reference: Size): Candidate[] {
  let remaining = sortedMatches(matches);
  const candidates: Candidate[] = [];
  while (remaining.length >= minInliers && candidates.length < 3) {
    const fit = bestFit(remaining, piece, reference);
    if (!fit) break;
    candidates.push(fit.candidate);
    const explained = new Set(fit.inliers);
    remaining = remaining.filter((match) => !explained.has(match));
  }
  return rankCandidates(candidates, piece);
}
