import type { Point, Pose, Raster, Size } from "../types";
import type { pieceView } from "./views";

export type PieceFrame = ReturnType<typeof pieceView>;

/** Downsample the photo to reduce close-up print grain before the fine comparison. */
export function focusedPiece({ image }: PieceFrame, points: Point[]) {
  const side = 156;
  const source = new OffscreenCanvas(image.width, image.height);
  const surface = source.getContext("2d");
  const target = new OffscreenCanvas(side, side).getContext("2d");
  if (!surface || !target) throw new Error("Impossible de préparer la vue détaillée de la pièce.");
  try {
    const pixels = surface.createImageData(image.width, image.height);
    pixels.data.set(image.data);
    surface.putImageData(pixels, 0, 0);
    target.fillStyle = "#808080";
    target.fillRect(0, 0, side, side);
    target.imageSmoothingQuality = "high";
    target.drawImage(source, 0, 0, side, side);
    return {
      image: target.getImageData(0, 0, side, side),
      points: points.map(({ x, y }) => ({ x: x * side / image.width, y: y * side / image.height })),
    };
  } finally {
    source.width = source.height = 1;
  }
}

/** Look at the reference in the seeded orientation and scale, without masking its contents. */
export function focusedReference(reference: Raster, frame: PieceFrame, piece: Size, pose: Pose) {
  const side = 192;
  const data = new Uint8ClampedArray(side * side * 4);
  const scale = pose.scale * frame.image.width / side;
  const a = scale * Math.cos(pose.angle), b = scale * Math.sin(pose.angle);
  const centerX = (frame.x + piece.width / 2) * side / frame.image.width;
  const centerY = (frame.y + piece.height / 2) * side / frame.image.height;
  function project({ x, y }: Point): Point {
    return { x: pose.x + a * (x - centerX) - b * (y - centerY), y: pose.y + b * (x - centerX) + a * (y - centerY) };
  }
  for (let y = 0; y < side; y++) {
    for (let x = 0; x < side; x++) {
      const p = project({ x: x + 0.5, y: y + 0.5 });
      const col = Math.floor(p.x - 0.5), row = Math.floor(p.y - 0.5);
      const i = (y * side + x) * 4;
      data[i + 3] = 255;
      if (col < 0 || row < 0 || col + 1 >= reference.width || row + 1 >= reference.height) {
        data[i] = data[i + 1] = data[i + 2] = 128;
        continue;
      }
      const dx = p.x - (col + 0.5), dy = p.y - (row + 0.5);
      const start = (row * reference.width + col) * 4;
      for (let c = 0; c < 3; c++) {
        const j = start + c;
        const lower = j + reference.width * 4;
        const top = reference.data[j] * (1 - dx) + reference.data[j + 4] * dx;
        const bottom = reference.data[lower] * (1 - dx) + reference.data[lower + 4] * dx;
        data[i + c] = top * (1 - dy) + bottom * dy;
      }
    }
  }
  return { image: { width: side, height: side, data }, project };
}
