import assert from "node:assert/strict";
import { test } from "node:test";
import { confirmPose, fitCandidates, rankCandidates, rankProposals, type Correspondence } from "../../src/geometry";
import type { Point, Pose } from "../../src/types";

const piece = { width: 100, height: 80 };
const opaquePiece = { ...piece, data: new Uint8ClampedArray(piece.width * piece.height * 4).fill(255) };
const reference = { width: 1000, height: 780 };
const points: Point[] = [
  { x: 16.5, y: 12.5 }, { x: 81.5, y: 30.5 }, { x: 23.5, y: 63.5 },
  { x: 62.5, y: 70.5 }, { x: 43.5, y: 48.5 }, { x: 44.5, y: 19.5 },
  { x: 73.5, y: 57.5 }, { x: 58.5, y: 30.5 }, { x: 31.5, y: 34.5 },
];

function project(source: Point, pose: Pose): Point {
  const x = source.x - piece.width / 2;
  const y = source.y - piece.height / 2;
  return {
    x: pose.x + pose.scale * (Math.cos(pose.angle) * x - Math.sin(pose.angle) * y),
    y: pose.y + pose.scale * (Math.sin(pose.angle) * x + Math.cos(pose.angle) * y),
  };
}

function matches(pose: Pose, score = 0.8, source = points): Correspondence[] {
  return source.map((point) => ({ source: point, target: project(point, pose), score }));
}

test("retrouve le centre, l’échelle et la rotation en présence de points aberrants", () => {
  const expected = { x: 700.25, y: 321.75, angle: -0.75, scale: 0.32 };
  const outliers = points.map((point, i) => ({
    source: point, target: { x: 10 + i * 75, y: 730 - i * i * 5 }, score: 0.9,
  }));
  const result = fitCandidates([...outliers, ...matches(expected)], piece, reference);
  assert.equal(result.length, 1);
  assert.equal(result[0].inliers, points.length);
  for (const key of ["x", "y", "angle", "scale"] as const) {
    assert.ok(Math.abs(result[0].pose[key] - expected[key]) < 0.0001, key);
  }
});

test("préserve deux poses plausibles et fusionne les estimations de tuiles qui se chevauchent", () => {
  const first = { x: 450, y: 320, angle: 0.3, scale: 0.7 };
  const second = { x: 710, y: 260, angle: -1.5, scale: 0.8 };
  const repeated = { ...first, x: first.x + 2, angle: first.angle + 0.06 };
  const result = rankCandidates([
    ...fitCandidates(matches(first), piece, reference),
    ...fitCandidates(matches(repeated, 0.72), piece, reference),
    ...fitCandidates(matches(second, 0.76), piece, reference),
  ], piece);
  assert.equal(result.length, 2);
  assert.ok(Math.abs(result[0].pose.x - first.x) < 0.01);
  assert.ok(Math.abs(result[1].pose.x - second.x) < 0.01);
  assert.equal(fitCandidates([...matches(first), ...matches(second)], piece, reference).length, 2);
});

test("classe les poses peu soutenues et les pistes visuelles après la pose vérifiée", () => {
  const pose = { x: 200, y: 120, angle: -0.75, scale: 0.6 };
  const best = { pose, inliers: 17, rmse: 1.5, quality: 9 };
  const sparse = { ...best, pose: { ...pose, x: 340 }, inliers: 8, quality: 6 };
  const low = { ...best, pose: { ...pose, x: 460 }, quality: 2 };
  const betterDuplicate = { ...best, pose: { ...pose, x: 204 }, inliers: 11, quality: 10 };
  const hints = [600, 201, -40].map((x) => ({ pose: { ...pose, x }, correlation: 0.63 }));
  const ranked = rankProposals([betterDuplicate, low, best, sparse], [], hints, opaquePiece, reference);
  assert.deepEqual(ranked.map(({ pose, source, uncertain }) => [pose.x, source, uncertain]), [
    [200, "geometry", false], [340, "geometry", true], [460, "geometry", true], [600, "visual", true],
  ]);
  assert.equal(rankProposals(
    Array.from({ length: 10 }, (_, index) => ({ ...low, pose: { ...pose, x: 100 + index * 80 } })),
    [], [], opaquePiece, reference,
  ).length, 8);
});

test("s’abstient avec des points alignés, dupliqués ou une pose hors de l’image", () => {
  const pose = { x: 200, y: 100, angle: -0.2, scale: 0.4 };
  assert.deepEqual(fitCandidates(matches(pose, 0.9, points.map(({ x }) => ({ x, y: 50 }))), piece, reference), []);
  const good = matches(pose);
  assert.deepEqual(fitCandidates(Array(10).fill(good[0]), piece, reference), []);
  assert.deepEqual(fitCandidates(matches({ ...pose, x: -40 }), piece, reference), []);
  assert.deepEqual(fitCandidates(good.slice(0, 5), piece, reference), []);
});

test("une pose ciblée peut être recentrée par des points cohérents, y compris avec des points aberrants", () => {
  const expected = { x: 700, y: 350, angle: -0.15, scale: 0.6 };
  const hint = { ...expected, x: 706, y: 348 };
  const correct = matches(expected).slice(0, 5);
  const outliers = matches({ ...expected, x: 660, y: 410 });
  const result = confirmPose(hint, [...outliers, ...correct], opaquePiece, reference);
  assert.ok(result);
  assert.equal(result.inliers, correct.length);
  assert.ok(Math.hypot(result.pose.x - expected.x, result.pose.y - expected.y) < 0.01);
  assert.equal(result.pose.scale, hint.scale);
  assert.equal(result.pose.angle, hint.angle);
});

test("une pose ciblée exige des correspondances distinctes, réparties et proches", () => {
  const pose = { x: 200, y: 100, angle: -0.2, scale: 0.5 };
  const aligned = points.map(({ x }) => ({ x, y: 50 }));
  assert.equal(confirmPose(pose, matches(pose, 0.9, aligned), opaquePiece, reference), null);
  assert.equal(confirmPose(pose, Array(10).fill(matches(pose)[0]), opaquePiece, reference), null);
  assert.equal(confirmPose(pose, matches({ ...pose, x: 240 }), opaquePiece, reference), null);
  assert.equal(confirmPose(pose, matches(pose).slice(0, 4), opaquePiece, reference), null);
});

test("en bord d’image, les coins transparents ne font pas rejeter une silhouette visible", () => {
  const cutout = { ...piece, data: new Uint8ClampedArray(piece.width * piece.height * 4) };
  for (let y = 0; y < piece.height; y++) {
    for (let x = 0; x < piece.width; x++) {
      if (Math.abs(x + 0.5 - 50) / 50 + Math.abs(y + 0.5 - 40) / 40 <= 1) {
        cutout.data[(y * piece.width + x) * 4 + 3] = 255;
      }
    }
  }
  const source = [
    { x: 29.5, y: 26.5 }, { x: 70.5, y: 27.5 }, { x: 25.5, y: 45.5 },
    { x: 70.5, y: 56.5 }, { x: 49.5, y: 63.5 }, { x: 54.5, y: 16.5 },
  ];
  const pose = { x: 37, y: 100, angle: Math.PI / 4, scale: 1 };
  const result = confirmPose(pose, matches(pose, 0.8, source), cutout, reference);
  assert.equal(result?.inliers, source.length);

  const outside = { ...pose, x: 10 };
  assert.equal(confirmPose(outside, matches(outside, 0.8, source), cutout, reference), null);
});
