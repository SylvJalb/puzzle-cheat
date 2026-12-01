import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import { createReadStream } from "node:fs";
import { copyFile, mkdir, readFile, rename, rm, stat, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import pin from "../models/flexglue.json" with { type: "json" };

const directory = new URL("../.flexglue/models/", import.meta.url);
const manifest = new URL("flexglue-web256.json", directory);
const roles = ["descriptor", "matcher"];
const source = process.argv[2];

async function checksum(path, name) {
  const hash = createHash("sha256");
  const bytes = (await stat(path)).size;
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return { name, bytes, sha256: hash.digest("hex") };
}

if (source === "--verify") {
  const actual = JSON.parse(await readFile(manifest, "utf8"));
  if (actual.commit !== pin.commit || actual.side !== pin.browser.side || actual.checkpointSha256 !== pin.checkpoint.sha256) {
    throw new Error("Origine de l’export FlexGlue inconnue.");
  }
  for (const role of roles) {
    const name = pin.browser[role];
    const asset = await checksum(new URL(name, directory), name);
    if (asset.name !== actual[role]?.name || asset.bytes !== actual[role]?.bytes || asset.sha256 !== actual[role]?.sha256) {
      throw new Error(`${name} : empreinte ou taille différente du manifeste.`);
    }
    console.log(asset);
  }
} else {
  if (!source) throw new Error("Usage : npm run models:browser -- DOSSIER_EXPORT_256 | --verify");
  const validator = fileURLToPath(new URL("validate-browser-export.py", import.meta.url));
  const validation = spawnSync(process.env.FLEXGLUE_PYTHON ?? "python3", [validator, resolve(source)], { stdio: "inherit" });
  if (validation.status !== 0) throw new Error("Validation ONNX impossible. Utilisez le Python de l’export via FLEXGLUE_PYTHON.");
  const output = {
    commit: pin.commit, side: pin.browser.side, checkpointSha256: pin.checkpoint.sha256,
  };
  await mkdir(directory, { recursive: true });
  const temp = new URL(`./installation-${process.pid}/`, directory);
  await mkdir(temp);
  try {
    for (const role of roles) {
      const path = resolve(source, `flexglue_${role}.onnx`);
      const name = pin.browser[role];
      const destination = new URL(name, temp);
      if (fileURLToPath(new URL(name, directory)) === path) throw new Error("Indiquez le dossier de sortie de l’export upstream.");
      await copyFile(path, destination);
      output[role] = await checksum(destination, name);
      console.log(output[role]);
    }
    const stagedManifest = new URL("flexglue-web256.json", temp);
    await writeFile(stagedManifest, JSON.stringify(output, null, 2) + "\n");
    for (const role of roles) await rename(new URL(pin.browser[role], temp), new URL(pin.browser[role], directory));
    await rename(stagedManifest, manifest);
  } finally {
    await rm(temp, { recursive: true, force: true });
  }
}
