import { browserModels, officialModels } from "../../src/flexglue/models";
import { FlexGlueRuntime, webGpuAdapter, type Backend } from "../../src/flexglue/runtime";
import type { Raster } from "../../src/types";

export async function adapter() {
  const result = await webGpuAdapter();
  return { available: !!result, fallback: result?.info?.isFallbackAdapter, description: result?.info?.description };
}

async function read(path: string): Promise<Raster> {
  const bitmap = await createImageBitmap(await (await fetch(path)).blob());
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const context = canvas.getContext("2d")!;
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  return context.getImageData(0, 0, canvas.width, canvas.height);
}

function grid({ width, height }: Raster) {
  const points = [];
  for (let y = 1; y < 36; y++) {
    for (let x = 1; x < 36; x++) points.push({ x: width * x / 36, y: height * y / 36 });
  }
  return points;
}

// Retained FP32 conversion from the first browser version, for like-for-like comparisons.
const reference256 = {
  side: 256,
  descriptor: { name: "flexglue_descriptor_web256.onnx", bytes: 359445036, sha256: "f46f1f2394cdc04406dfe491285f284e5dab351ce1317dec87cba06ef3bccf36" },
  matcher: { name: "flexglue_matcher_web256.onnx", bytes: 186753316, sha256: "1d6f7fe3267caeb66da69ed6b60a8292004b2bf2c99f49852f47941e5a1e672f" },
};

export type Variant = "browser" | "official" | "reference256";
export async function berlin(backend: Backend, variant: Variant) {
  const start = performance.now();
  const modelDirectory = new URL("/models/", location.href);
  const runtime = await FlexGlueRuntime.create({
    backend,
    assetDirectory: new URL("/inference/", location.href),
    modelDirectory,
    models: variant === "browser" ? await browserModels(modelDirectory) : { official: officialModels, reference256 }[variant],
  });
  const created = performance.now();
  const images = await Promise.all([read("/fixtures/berlin1.jpg"), read("/fixtures/berlin2.jpg")]);
  const features = [];
  for (const image of images) features.push(await runtime.describe(image, grid(image)));
  const described = performance.now();
  console.info("Descripteurs Berlin calculés", Math.round(described - created), "ms");
  const first = await runtime.match(features[0], features[1], 9);
  const cold = performance.now();
  const second = await runtime.match(features[0], features[1], 9);
  const warm = performance.now();
  features.forEach(({ tensor }) => tensor.dispose());
  await runtime.release();
  return {
    backend, variant,
    initializationMs: Math.round(created - start),
    descriptionMs: Math.round(described - created),
    coldMs: Math.round(cold - described),
    warmMs: Math.round(warm - cold),
    coldPairs: first.pairs.length,
    warmPairs: second.pairs.length,
    covisibility: first.covisibility,
    sample: first.pairs.slice(0, 3),
  };
}
