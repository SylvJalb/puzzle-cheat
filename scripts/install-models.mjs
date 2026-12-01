import { createHash } from "node:crypto";
import { createReadStream, createWriteStream } from "node:fs";
import { mkdir, rename, rm, stat } from "node:fs/promises";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import pin from "../models/flexglue.json" with { type: "json" };

const directory = new URL("../.flexglue/models/", import.meta.url);
const samples = new URL("../.flexglue/fixtures/", import.meta.url);
const args = new Set(process.argv.slice(2));
const verifyOnly = args.has("--verify");
const assets = args.has("--checkpoint") ? [pin.checkpoint] : [pin.descriptor, pin.matcher];

if (args.has("--fp16")) assets.push(pin.matcherFp16);
if ([...args].some((arg) => !["--verify", "--fp16", "--samples", "--checkpoint", "--accept-dinov3"].includes(arg))) {
  throw new Error("Usage : npm run models -- [--accept-dinov3 | --verify] [--fp16 | --checkpoint] [--samples]");
}
if (!verifyOnly && !args.has("--accept-dinov3")) {
  console.error(`Consultez https://github.com/${pin.upstream}/releases/download/${pin.release}/DINOv3_LICENSE.md avant de relancer avec --accept-dinov3.`);
  process.exit(1);
}

async function verify(path, asset) {
  if (asset.bytes && (await stat(path)).size !== asset.bytes) throw new Error("Taille différente de la version épinglée.");
  const hash = createHash("sha256");
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  if (hash.digest("hex") !== asset.sha256) throw new Error("SHA256 différent de la version épinglée.");
}

async function install(asset, directory, source) {
  const destination = new URL(asset.name, directory);
  try {
    await verify(destination, asset);
    console.log(`${asset.name} vérifié (SHA256).`);
    return;
  } catch (error) {
    if (verifyOnly) throw new Error(`${asset.name} : ${error.message}`, { cause: error });
  }

  await mkdir(directory, { recursive: true });
  const temporary = new URL(`${asset.name}.${process.pid}.part`, directory);
  console.log(`Téléchargement de ${asset.name}…`);
  try {
    const response = await fetch(source, { signal: AbortSignal.timeout(600_000) });
    if (!response.ok || !response.body) throw new Error(`HTTP ${response.status} · ${source}`);
    await pipeline(Readable.fromWeb(response.body), createWriteStream(temporary, { flags: "wx" }));
    await verify(temporary, asset);
    await rename(temporary, destination);
    console.log(`${asset.name} vérifié (SHA256).`);
  } finally {
    await rm(temporary, { force: true });
  }
}

for (const asset of assets) {
  await install(asset, directory, `https://github.com/${pin.upstream}/releases/download/${pin.release}/${asset.name}`);
}
if (args.has("--samples")) {
  for (const asset of pin.samples) {
    await install(asset, samples, `https://raw.githubusercontent.com/${pin.upstream}/${pin.commit}/assets/${asset.name}`);
  }
}
