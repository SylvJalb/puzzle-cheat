import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { copyFile, mkdir, mkdtemp, readFile, rename, rm, writeFile } from "node:fs/promises";
import { isDeepStrictEqual } from "node:util";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createBrotliDecompress } from "node:zlib";
import { precompress } from "./brotli.mjs";
import pin from "../models/flexglue.json" with { type: "json" };

const directory = fileURLToPath(new URL("../.flexglue/models/", import.meta.url));
const manifest = "flexglue-mobile.json";
const expected = { ...pin.browser, commit: pin.commit, checkpointSha256: pin.checkpoint.sha256 };
const source = process.argv[2];

async function verify(path, asset, compressed = false) {
  const hash = createHash("sha256");
  let bytes = 0;
  const file = createReadStream(path);
  for await (const chunk of compressed ? file.compose(createBrotliDecompress()) : file) {
    bytes += chunk.length;
    hash.update(chunk);
  }
  if (bytes !== asset.bytes) throw new Error(`Taille inattendue pour ${asset.name}.`);
  if (hash.digest("hex") !== asset.sha256) throw new Error(`SHA256 inattendu pour ${asset.name}.`);
  console.log(`${asset.name}${compressed ? ".br" : ""} vérifié (${asset.bytes} octets décodés).`);
}

if (source === "--verify") {
  if (!isDeepStrictEqual(JSON.parse(await readFile(join(directory, manifest), "utf8")), expected)) {
    throw new Error("Le manifeste installé diffère du profil quantifié épinglé.");
  }
  for (const asset of [expected.descriptor, expected.matcher]) {
    await verify(join(directory, asset.name), asset);
    await verify(join(directory, `${asset.name}.br`), asset, true);
  }
} else {
  if (!source) throw new Error("Usage : npm run models:browser -- DOSSIER_QUANTIFIÉ | --verify");
  await mkdir(directory, { recursive: true });
  const temp = await mkdtemp(join(directory, "installation-"));
  try {
    for (const role of ["descriptor", "matcher"]) {
      const asset = expected[role];
      const target = join(temp, asset.name);
      await copyFile(resolve(source, `flexglue_${role}.onnx`), target);
      await verify(target, asset);
      await precompress(target);
    }
    await writeFile(join(temp, manifest), JSON.stringify(expected, null, 2) + "\n");
    const assets = [expected.descriptor.name, expected.matcher.name];
    for (const name of [...assets, ...assets.map((name) => `${name}.br`), manifest]) {
      await rename(join(temp, name), join(directory, name));
    }
  } finally {
    await rm(temp, { recursive: true, force: true });
  }
}
