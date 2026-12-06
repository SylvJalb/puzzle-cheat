import { createReadStream, createWriteStream } from "node:fs";
import { copyFile, mkdtemp, rename, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";
import { checkedModel, manifestName, modelManifest } from "./browser-model-files.mjs";

const root = new URL("../", import.meta.url);
const output = fileURLToPath(new URL("out/", root));
const configuredUrl = process.env.PIECESPOT_MODELS_URL;
const includeLocal = process.env.PIECESPOT_BUNDLE_MODELS === "1";
const redirectStatuses = new Set([301, 302, 303, 307, 308]);
const maxRedirects = 5;

async function openModel(asset, remote) {
  if (!remote) return createReadStream(new URL(`.flexglue/models/${asset.name}`, root));
  const privateBlob = remote.hostname.endsWith(".private.blob.vercel-storage.com");
  const token = process.env.PIECESPOT_MODELS_TOKEN
    ?? (privateBlob ? process.env.VERCEL_OIDC_TOKEN ?? process.env.BLOB_READ_WRITE_TOKEN : undefined);
  let url = new URL(asset.name, remote);
  let authorization = token ? `Bearer ${token}` : undefined;
  const signal = AbortSignal.timeout(180_000);

  for (let redirects = 0; redirects <= maxRedirects; redirects++) {
    const response = await fetch(url, {
      redirect: "manual",
      headers: authorization ? { Authorization: authorization } : {},
      signal,
    });
    if (response.ok && response.body) return Readable.fromWeb(response.body);
    await response.body?.cancel().catch(() => {});
    if (!redirectStatuses.has(response.status)) throw new Error(`HTTP ${response.status} depuis PIECESPOT_MODELS_URL.`);

    const location = response.headers.get("location");
    const next = location ? URL.parse(location, url) : null;
    if (next?.protocol !== "https:" || next.username || next.password) {
      throw new Error("Redirection HTTPS invalide depuis PIECESPOT_MODELS_URL.");
    }
    if (next.origin !== url.origin) authorization = undefined;
    url = next;
  }
  throw new Error(`Trop de redirections depuis PIECESPOT_MODELS_URL (maximum ${maxRedirects}).`);
}

async function exportModels() {
  const remote = configuredUrl ? URL.parse(configuredUrl) : null;
  if (configuredUrl && (remote?.protocol !== "https:" || remote.username || remote.password || remote.search || remote.hash)) {
    throw new Error("PIECESPOT_MODELS_URL doit désigner un dossier HTTPS sans identifiants ni paramètres.");
  }
  if (remote && !remote.pathname.endsWith("/")) remote.pathname += "/";
  const temp = await mkdtemp(join(output, ".models-"));
  try {
    for (const asset of [modelManifest.descriptor, modelManifest.matcher]) {
      try {
        const source = await openModel(asset, remote);
        await pipeline(source, (stream) => checkedModel(stream, asset), createWriteStream(join(temp, asset.name)));
        console.log(`${asset.name} vérifié et inclus dans l’export.`);
      } catch (error) {
        throw new Error(`Impossible d’inclure ${asset.name} dans l’export : ${error.message}`, { cause: error });
      }
    }
    for (const name of ["DINOv3_LICENSE.md", "FlexGlue_LICENSE.txt"]) {
      await copyFile(new URL(`models/licenses/${name}`, root), join(temp, name));
    }
    await writeFile(join(temp, manifestName), JSON.stringify(modelManifest, null, 2) + "\n");
    await rename(temp, join(output, "models"));
  } finally {
    await rm(temp, { recursive: true, force: true });
  }
}

if (configuredUrl || includeLocal) await exportModels();
else if (process.env.VERCEL === "1") {
  console.warn("Export PieceSpot sans les fichiers de recherche. Voir « Déployer sur Vercel » dans le README.");
}
