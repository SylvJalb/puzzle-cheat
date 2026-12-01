import { copyFile, mkdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const root = new URL("../", import.meta.url);
const runtime = new URL("./", import.meta.resolve("onnxruntime-web/webgpu"));
const assets = new URL("public/inference/", root);

await mkdir(assets, { recursive: true });
await Promise.all(["ort-wasm-simd-threaded.asyncify.mjs", "ort-wasm-simd-threaded.asyncify.wasm"].map(
  (file) => copyFile(new URL(file, runtime), new URL(file, assets)),
));

const target = process.argv[2] === "--probe"
  ? ["tests/e2e/flexglue-probe.ts", ".qa/flexglue-probe.mjs"]
  : ["src/flexglue/worker.ts", "public/inference/flexglue-worker.mjs"];

await build({
  absWorkingDir: fileURLToPath(root),
  entryPoints: [target[0]],
  outfile: target[1],
  platform: "browser",
  format: "esm",
  target: "es2022",
  conditions: ["onnxruntime-web-use-extern-wasm"],
  bundle: true,
  minify: true,
});
