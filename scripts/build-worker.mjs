import { copyFile, mkdir, rm } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";
import { precompress } from "./brotli.mjs";

const root = new URL("../", import.meta.url);
const assets = new URL("public/inference/", root);
const probe = process.argv.includes("--probe");
const gpuProbe = probe && process.env.FLEXGLUE_BACKEND === "webgpu";

if (!probe) {
  await mkdir(assets, { recursive: true });
  for (const ext of ["mjs", "wasm"]) {
    const name = `ort-wasm-simd-threaded.${ext}`;
    await copyFile(fileURLToPath(import.meta.resolve(`onnxruntime-web/${name}`)), new URL(name, assets));
    await rm(new URL(`ort-wasm-simd-threaded.asyncify.${ext}`, assets), { force: true });
  }
  await precompress(fileURLToPath(new URL("ort-wasm-simd-threaded.wasm", assets)));

  const legal = new URL("public/legal/", root);
  await mkdir(legal, { recursive: true });
  await Promise.all([
    copyFile(new URL("LICENSE.md", root), new URL("LICENSE.txt", legal)),
    copyFile(new URL("THIRD_PARTY_NOTICES.txt", root), new URL("THIRD_PARTY_NOTICES.txt", legal)),
  ]);
}

await build({
  absWorkingDir: fileURLToPath(root),
  entryPoints: [probe ? "tests/e2e/flexglue-probe.ts" : "src/flexglue/worker.ts"],
  outfile: probe ? ".qa/flexglue-probe.mjs" : "public/inference/flexglue-worker.mjs",
  platform: "browser",
  format: "esm",
  target: "es2022",
  conditions: ["onnxruntime-web-use-extern-wasm"],
  alias: gpuProbe ? { "onnxruntime-web/wasm": "onnxruntime-web/webgpu" } : {},
  bundle: true,
  minify: true,
});
