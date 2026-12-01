import * as ort from "onnxruntime-web/wasm";
import type { Point, Raster, Size } from "../types";
import { descriptorInput, pointInput } from "./input";
import { readModelBytes, officialModels, type ModelBundle } from "./models";

export type Backend = "wasm" | "webgpu";
type Model = ModelBundle["descriptor"];

type LoaderOptions = {
  backend: Backend;
  assetDirectory: URL;
  modelDirectory: URL;
  models?: ModelBundle;
  onBytes?: (bytes: number) => void;
  onPrepare?: () => void;
};

export async function webGpuAdapter() {
  const gpu = (navigator as Navigator & {
    gpu?: { requestAdapter: () => Promise<{ info?: { isFallbackAdapter?: boolean; architecture?: string; description?: string } } | null> };
  }).gpu;
  return await gpu?.requestAdapter() ?? null;
}

export type Features = { size: Size; tensor: ort.Tensor; points: Point[] };

export class FlexGlueRuntime {
  private constructor(
    private readonly descriptor: ort.InferenceSession,
    private readonly matcher: ort.InferenceSession,
    private readonly side: number,
  ) {}

  static async create({
    backend, assetDirectory, modelDirectory, models = officialModels, onBytes = () => {}, onPrepare,
  }: LoaderOptions) {
    ort.env.logLevel = "error";
    ort.env.wasm.numThreads = globalThis.crossOriginIsolated ? Math.max(1, Math.min(navigator.hardwareConcurrency || 1, 4)) : 1;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = assetDirectory.href;
    if (backend === "webgpu" && !await webGpuAdapter()) throw new Error("Adaptateur WebGPU indisponible.");
    const options: ort.InferenceSession.SessionOptions = {
      executionProviders: backend === "webgpu" ? ["webgpu", "wasm"] : ["wasm"],
      graphOptimizationLevel: backend === "wasm" ? "all" : "basic",
      enableCpuMemArena: false,
      enableMemPattern: false,
      logSeverityLevel: 3,
    };
    async function open(model: Model, offset: number) {
      const bytes = await readModelBytes(model, modelDirectory, (received) => onBytes(offset + received));
      onPrepare?.();
      return await ort.InferenceSession.create(bytes, options);
    }
    const descriptor = await open(models.descriptor, 0);
    try {
      const matcher = await open(models.matcher, models.descriptor.bytes);
      return new FlexGlueRuntime(descriptor, matcher, models.side);
    } catch (error) {
      await descriptor.release();
      throw error;
    }
  }

  async describe(image: Raster, points: Point[]): Promise<Features> {
    const side = this.side;
    const input = new ort.Tensor("float32", descriptorInput(image, side), [1, 3, side, side]);
    try {
      const output = await this.descriptor.run({ image: input });
      return { size: { width: image.width, height: image.height }, tensor: output.features, points };
    } finally {
      input.dispose();
    }
  }

  async match(first: Features, second: Features, maxDistance = 3, minCovisibility = 0) {
    const pointTensor = (points: Point[]) => new ort.Tensor("float32", pointInput(points), [1, points.length, 2]);
    const sizeTensor = (size: Size) => new ort.Tensor("float32", [size.width, size.height], [1, 2]);
    const scalar = (value: number) => new ort.Tensor("float32", [value], []);
    const inputs = {
      kpts0: pointTensor(first.points),
      kpts1: pointTensor(second.points),
      image_size0: sizeTensor(first.size),
      image_size1: sizeTensor(second.size),
      filter_threshold: scalar(0.1),
      max_distance_px: scalar(maxDistance),
      min_covisibility: scalar(minCovisibility),
    };
    try {
      const output = await this.matcher.run({ ...inputs, features0: first.tensor, features1: second.tensor });
      try {
        const indices = output.matches0.data as BigInt64Array;
        const scores = output.mscores0.data as Float32Array;
        return {
          pairs: first.points.flatMap((source, i) => {
            const target = second.points[Number(indices[i])];
            return target && Number.isFinite(scores[i]) ? [{ source, target, score: scores[i] }] : [];
          }),
          covisibility: Number(output.covisibility_score.data[0]),
        };
      } finally {
        Object.values(output).forEach((tensor) => tensor.dispose());
      }
    } finally {
      Object.values(inputs).forEach((tensor) => tensor.dispose());
    }
  }

  async release() {
    await Promise.all([this.descriptor.release(), this.matcher.release()]);
  }
}
