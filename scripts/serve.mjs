import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import { createServer } from "node:http";
import { extname, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const out = resolve(root, "out");
const qa = process.argv.includes("--qa");
const port = Number(process.env.PORT ?? 4173);
const types = {
  ".css": "text/css",
  ".html": "text/html; charset=utf-8",
  ".jpg": "image/jpeg",
  ".json": "application/json",
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".onnx": "application/octet-stream",
  ".txt": "text/plain; charset=utf-8",
  ".wasm": "application/wasm",
};

function route(path) {
  if (path.startsWith("/models/")) return resolve(root, ".flexglue/models", path.slice(8));
  if (qa) {
    if (path === "/probe.mjs") return resolve(root, ".qa/flexglue-probe.mjs");
    if (/^\/fixtures\/berlin[12]\.jpg$/.test(path)) return resolve(root, ".flexglue", path.slice(1));
  }
  return resolve(out, `.${path.endsWith("/") ? `${path}index.html` : path}`);
}

createServer(async (request, response) => {
  response.setHeader("Cross-Origin-Opener-Policy", "same-origin");
  response.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
  response.setHeader("Cross-Origin-Resource-Policy", "same-origin");
  response.setHeader("X-Content-Type-Options", "nosniff");
  if (request.method !== "GET" && request.method !== "HEAD") {
    response.writeHead(405, { Allow: "GET, HEAD" }).end();
    return;
  }
  try {
    const path = decodeURIComponent(new URL(request.url, "http://localhost").pathname);
    if (path.split("/").some((part) => part.startsWith(".")) || path.includes("\\")) throw new Error("Route invalide");
    if (path.startsWith("/models/") && !/^\/models\/(flexglue_[a-z0-9_]+\.onnx|flexglue-web256\.json)$/.test(path)) {
      throw new Error("Route invalide");
    }
    const file = route(path);
    if (!file.startsWith(resolve(root) + sep)) throw new Error("Route invalide");
    const info = await stat(file);
    if (!info.isFile()) throw new Error("Fichier indisponible");
    response.writeHead(200, {
      "Content-Type": types[extname(file)] ?? "application/octet-stream",
      "Content-Length": info.size,
    });
    if (request.method === "HEAD") response.end();
    else {
      const stream = createReadStream(file);
      stream.on("error", () => response.destroy());
      response.on("close", () => stream.destroy());
      stream.pipe(response);
    }
  } catch {
    response.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" }).end("Fichier indisponible");
  }
}).listen(port, "127.0.0.1", () => console.log(`Puzzle Cheat · http://127.0.0.1:${port}`));
