import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { createBrotliDecompress } from "node:zlib";
import pin from "../models/flexglue.json" with { type: "json" };

export const manifestName = "flexglue-mobile.json";
export const modelManifest = { ...pin.browser, commit: pin.commit, checkpointSha256: pin.checkpoint.sha256 };

export async function* checkedModel(stream, asset) {
  const hash = createHash("sha256");
  let bytes = 0;
  for await (const chunk of stream) {
    bytes += chunk.length;
    if (bytes > asset.bytes) throw new Error(`Taille inattendue pour ${asset.name}.`);
    hash.update(chunk);
    yield chunk;
  }
  if (bytes !== asset.bytes) throw new Error(`Taille inattendue pour ${asset.name}.`);
  if (hash.digest("hex") !== asset.sha256) throw new Error(`SHA256 inattendu pour ${asset.name}.`);
}

export async function verifyBrowserFile(path, asset, compressed = false) {
  const file = createReadStream(path);
  const stream = compressed ? file.compose(createBrotliDecompress()) : file;
  const verification = checkedModel(stream, asset);
  while (!(await verification.next()).done) {
    // Drain the stream so the length and digest can be checked.
  }
  console.log(`${asset.name}${compressed ? ".br" : ""} vérifié (${asset.bytes} octets décodés).`);
}
