import { copyFile, mkdir, mkdtemp, readFile, rename, rm, writeFile } from "node:fs/promises";
import { isDeepStrictEqual } from "node:util";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { manifestName, modelManifest, verifyBrowserFile } from "./browser-model-files.mjs";
import { precompress } from "./brotli.mjs";

const directory = fileURLToPath(new URL("../.flexglue/models/", import.meta.url));
const source = process.argv[2];

if (source === "--verify") {
  if (!isDeepStrictEqual(JSON.parse(await readFile(join(directory, manifestName), "utf8")), modelManifest)) {
    throw new Error("Le manifeste installé diffère du profil quantifié épinglé.");
  }
  for (const asset of [modelManifest.descriptor, modelManifest.matcher]) {
    await verifyBrowserFile(join(directory, asset.name), asset);
    await verifyBrowserFile(join(directory, `${asset.name}.br`), asset, true);
  }
} else {
  if (!source) throw new Error("Usage : npm run models:browser -- DOSSIER_QUANTIFIÉ | --verify");
  await mkdir(directory, { recursive: true });
  const temp = await mkdtemp(join(directory, "installation-"));
  try {
    for (const role of ["descriptor", "matcher"]) {
      const asset = modelManifest[role];
      const target = join(temp, asset.name);
      await copyFile(resolve(source, `flexglue_${role}.onnx`), target);
      await verifyBrowserFile(target, asset);
      await precompress(target);
    }
    await writeFile(join(temp, manifestName), JSON.stringify(modelManifest, null, 2) + "\n");
    const assets = [modelManifest.descriptor.name, modelManifest.matcher.name];
    for (const name of [...assets, ...assets.map((name) => `${name}.br`), manifestName]) {
      await rename(join(temp, name), join(directory, name));
    }
  } finally {
    await rm(temp, { recursive: true, force: true });
  }
}
