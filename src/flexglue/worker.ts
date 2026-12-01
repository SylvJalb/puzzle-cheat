import { fitCandidates, rankCandidates } from "../geometry";
import type { Candidate, Photo, Raster, Rect } from "../types";
import { browserModels, MissingModel } from "./models";
import type { Progress, SearchRequest, WorkerReply } from "./protocol";
import { FlexGlueRuntime, type Features } from "./runtime";
import { cropRaster, pieceView, referenceRegions, texturePoints } from "./views";

const scope = self as unknown as {
  postMessage: (message: WorkerReply) => void;
  onmessage: (event: MessageEvent<SearchRequest>) => void;
};

let runtime: FlexGlueRuntime | undefined;
let referenceId: string | undefined;
let reference: Raster | undefined;
const views = new Map<number, Features>();
let busy = false;

async function decode(photo: Photo): Promise<Raster> {
  const bitmap = await createImageBitmap(photo.image);
  const canvas = new OffscreenCanvas(photo.width, photo.height);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  try {
    if (!context) throw new Error("OffscreenCanvas indisponible.");
    context.drawImage(bitmap, 0, 0);
    return context.getImageData(0, 0, photo.width, photo.height);
  } finally {
    bitmap.close();
    canvas.width = canvas.height = 1;
  }
}

async function describeReference(engine: FlexGlueRuntime, raster: Raster, region: Rect, index: number) {
  const cached = views.get(index);
  if (cached) return cached;
  const crop = cropRaster(raster, region);
  const description = await engine.describe(crop, texturePoints(crop, 47, false));
  views.set(index, description);
  return description;
}

async function search({ id, reference: photo, cutout }: SearchRequest) {
  const start = performance.now();
  if (typeof OffscreenCanvas !== "function" || typeof createImageBitmap !== "function" || typeof WebAssembly !== "object") {
    throw new Error("Ce navigateur ne permet pas le calcul local dans un worker.");
  }
  function report(progress: Progress) {
    scope.postMessage({ id, event: "progress", progress });
  }
  let lastProgress = 0;
  const timings = { preparationMs: 0, descriptorMs: 0, matcherMs: 0 };
  if (!runtime) {
    const modelDirectory = new URL("../models/", import.meta.url);
    const models = await browserModels(modelDirectory);
    const modelBytes = models.descriptor.bytes + models.matcher.bytes;
    report({ stage: "download", bytes: 0, total: modelBytes });
    runtime = await FlexGlueRuntime.create({
      backend: "wasm",
      assetDirectory: new URL("./", import.meta.url),
      modelDirectory,
      models,
      onBytes: (bytes) => {
        const now = performance.now();
        if (now - lastProgress < 230 && bytes !== modelBytes) return;
        lastProgress = now;
        report({ stage: "download", bytes, total: modelBytes });
      },
      onPrepare: () => report({ stage: "prepare" }),
    });
    timings.preparationMs = Math.round(performance.now() - start);
  }
  if (referenceId !== photo.id || !reference) {
    for (const { tensor } of views.values()) tensor.dispose();
    views.clear();
    reference = await decode(photo);
    referenceId = photo.id;
  }

  const cachedViews = views.size;
  const piece = pieceView(await decode(cutout));
  const points = texturePoints(piece.image, 16, true);
  const regions = referenceRegions(photo);
  const candidates: Candidate[] = [];
  let searchedViews = 0;

  if (points.length >= 6) {
    report({ stage: "match", current: 1, total: regions.length });
    const pieceStart = performance.now();
    const query = await runtime.describe(piece.image, points);
    timings.descriptorMs = Math.round(performance.now() - pieceStart);
    try {
      for (const [index, region] of regions.entries()) {
        report({ stage: "match", current: index + 1, total: regions.length });
        const viewStart = performance.now();
        const target = await describeReference(runtime, reference, region, index);
        const matchStart = performance.now();
        timings.descriptorMs += Math.round(matchStart - viewStart);
        const { pairs } = await runtime.match(query, target, 5, 0.12);
        timings.matcherMs += Math.round(performance.now() - matchStart);
        const mapped = pairs.map(({ source, target, score }) => ({
          source: { x: source.x - piece.x, y: source.y - piece.y },
          target: { x: target.x + region.x, y: target.y + region.y },
          score,
        }));
        candidates.push(...fitCandidates(mapped, cutout, photo));
        searchedViews++;
      }
    } finally {
      query.tensor.dispose();
    }
  }
  scope.postMessage({
    id, event: "result", result: {
      candidates: rankCandidates(candidates, cutout),
      elapsedMs: Math.round(performance.now() - start),
      timings,
      cachedViews,
      searchedViews,
    },
  });
}

scope.onmessage = async ({ data }) => {
  if (busy) return;
  busy = true;
  try {
    await search(data);
  } catch (error) {
    scope.postMessage({
      id: data.id, event: "error",
      reason: error instanceof MissingModel ? "assets" : "runtime",
      detail: error instanceof Error ? error.message : String(error),
    });
  } finally {
    busy = false;
  }
};
