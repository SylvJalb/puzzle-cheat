import type { Photo, Raster } from "./types";

export class PhotoError extends Error {}

const maxBytes = 25 * 1024 * 1024;
const maxPixels = 48_000_000;

export async function readPhoto(file: File, kind: "reference" | "piece") {
  if (file.size > maxBytes) {
    throw new PhotoError("Cette image est trop lourde. Essayez une version plus légère.", { cause: "Fichier de plus de 25 Mio." });
  }
  // A MIME allowlist also excludes SVG and documents with their own rendering rules.
  if (file.type && !/^image\/(jpeg|png|webp|avif|heic|heif)$/.test(file.type)) {
    throw new PhotoError("Ce fichier ne ressemble pas à une photo. Choisissez une image.", { cause: "Type de fichier non accepté." });
  }
  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(file);
  } catch (error) {
    throw new PhotoError("Impossible de lire cette image. Essayez une autre photo.", { cause: error });
  }
  const canvas = document.createElement("canvas");
  try {
    if (Math.min(bitmap.width, bitmap.height) < 64) {
      throw new PhotoError("Cette image est trop petite. Choisissez une image plus grande.", { cause: "Côté inférieur à 64 px." });
    }
    if (bitmap.width * bitmap.height > maxPixels) {
      throw new PhotoError("Cette image est trop grande. Essayez une version plus petite.", { cause: "Image de plus de 48 mégapixels." });
    }
    const factor = Math.min(1, (kind === "reference" ? 1800 : 960) / Math.max(bitmap.width, bitmap.height));
    canvas.width = Math.round(bitmap.width * factor);
    canvas.height = Math.round(bitmap.height * factor);
    if (Math.min(canvas.width, canvas.height) < 32) throw new PhotoError("Les proportions de cette image sont trop étirées.");
    const ctx = canvas.getContext("2d", { alpha: false, willReadFrequently: kind === "piece" });
    if (!ctx) throw new PhotoError("Le navigateur ne peut pas ouvrir l’image.");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  } finally {
    bitmap.close();
  }
  return canvas;
}

export async function encodePhoto(canvas: HTMLCanvasElement, type = "image/jpeg"): Promise<Photo> {
  const { width, height } = canvas;
  const image = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((blob) => blob ? resolve(blob) : reject(new PhotoError("Impossible de préparer l’image.")), type, 0.93);
  });
  return { image, width, height };
}

export function cutoutCanvas({ width, height, data }: Raster) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new PhotoError("Le navigateur ne peut pas créer le détourage.");
  const image = ctx.createImageData(width, height);
  image.data.set(data);
  ctx.putImageData(image, 0, 0);
  return canvas;
}
