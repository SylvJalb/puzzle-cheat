import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import { createServer } from "node:http";
import { extname, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const out = resolve(root, "out");
const qa = process.argv.includes("--qa");
const exportOnly = process.env.PIECESPOT_EXPORT_ONLY === "1";
const port = Number(process.env.PORT ?? 4173);
const types = {
  ".css": "text/css",
  ".html": "text/html; charset=utf-8",
  ".jpg": "image/jpeg",
  ".json": "application/json",
  ".md": "text/plain; charset=utf-8",
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".onnx": "application/octet-stream",
  ".txt": "text/plain; charset=utf-8",
  ".wasm": "application/wasm",
};

async function route(path) {
  if (path.startsWith("/models/")) {
    const name = path.slice("/models/".length);
    if (/^(DINOv3_LICENSE\.md|FlexGlue_LICENSE\.txt)$/.test(name)) {
      const bundled = resolve(out, "models", name);
      if (exportOnly || (await stat(bundled).catch(() => undefined))?.isFile()) return bundled;
      return resolve(root, "models/licenses", name);
    }
    if (!/^(flexglue_[a-z0-9_]+\.onnx|flexglue-mobile\.json)$/.test(name)) throw new Error("Route invalide");
    const installed = resolve(root, ".flexglue/models", name);
    if (!exportOnly && (await stat(installed).catch(() => undefined))?.isFile()) return installed;
    return resolve(out, "models", name);
  }
  if (qa) {
    if (/^\/inference\/ort-wasm-simd-threaded\.asyncify\.(mjs|wasm)$/.test(path)) return fileURLToPath(import.meta.resolve(`onnxruntime-web/${path.slice(11)}`));
    if (path === "/probe.mjs") return resolve(root, ".qa/flexglue-probe.mjs");
    if (/^\/fixtures\/berlin[12]\.jpg$/.test(path)) return resolve(root, ".flexglue", path.slice(1));
  }
  return resolve(out, `.${path.endsWith("/") ? `${path}index.html` : path}`);
}

createServer(async (request, response) => {
  if (!qa || process.env.FLEXGLUE_QA_SINGLE_THREAD !== "1") {
    response.setHeader("Cross-Origin-Opener-Policy", "same-origin");
    response.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
  }
  response.setHeader("Cross-Origin-Resource-Policy", "same-origin");
  response.setHeader("X-Content-Type-Options", "nosniff");
  if (request.method !== "GET" && request.method !== "HEAD") {
    response.writeHead(405, { Allow: "GET, HEAD" }).end();
    return;
  }
  try {
    const path = decodeURIComponent(new URL(request.url, "http://localhost").pathname);
    if (path.split("/").some((part) => part.startsWith(".")) || path.includes("\\")) throw new Error("Route invalide");
    const pinnedModel = /^\/models\/flexglue_(descriptor|matcher)_[a-f0-9]{16}\.onnx$/.test(path);
    if (pinnedModel) {
      response.setHeader("Cache-Control", "public, max-age=31536000, immutable");
    } else if (path === "/models/flexglue-mobile.json") {
      response.setHeader("Cache-Control", "no-cache");
    }
    const file = await route(path);
    if (!file.startsWith(resolve(root) + sep)) throw new Error("Route invalide");
    let representation = file;
    if (pinnedModel || path === "/inference/ort-wasm-simd-threaded.wasm") {
      response.setHeader("Vary", "Accept-Encoding");
      const encodings = (request.headers["accept-encoding"] ?? "").split(",");
      const brotli = encodings.some((entry) => {
        const [name, quality = "q=1"] = entry.trim().toLowerCase().split(/\s*;\s*/);
        return name === "br" && Number(quality.replace(/^q=/, "")) > 0;
      });
      if (brotli && (await stat(`${file}.br`).catch(() => undefined))?.isFile()) {
        representation = `${file}.br`;
        response.setHeader("Content-Encoding", "br");
      }
    }
    const info = await stat(representation);
    if (!info.isFile()) throw new Error("Fichier indisponible");
    response.writeHead(200, {
      "Content-Type": types[extname(file)] ?? "application/octet-stream",
      "Content-Length": info.size,
    });
    if (request.method === "HEAD") response.end();
    else {
      const stream = createReadStream(representation);
      stream.on("error", () => response.destroy());
      response.on("close", () => stream.destroy());
      stream.pipe(response);
    }
  } catch {
    response.removeHeader("Content-Encoding");
    response.setHeader("Cache-Control", "no-store");
    response.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" }).end("Fichier indisponible");
  }
}).listen(port, "127.0.0.1", () => console.log(`PieceSpot · http://127.0.0.1:${port}`));
