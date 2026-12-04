import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFile, mkdir, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test, type TestContext } from "node:test";
import { promisify } from "node:util";
import pin from "../../models/flexglue.json";

const scripts = ["export-browser-models.mjs", "browser-model-files.mjs"];
const licenses = ["DINOv3_LICENSE.md", "FlexGlue_LICENSE.txt"];
const exec = promisify(execFile);

async function buildFixture(t: TestContext) {
  const root = await mkdtemp(join(tmpdir(), "piecespot-export-"));
  t.after(() => rm(root, { force: true, recursive: true }));
  for (const directory of ["scripts", "models/licenses", "out", ".flexglue/models"]) {
    await mkdir(join(root, directory), { recursive: true });
  }
  for (const file of [...scripts.map((name) => `scripts/${name}`), ...licenses.map((name) => `models/licenses/${name}`)]) {
    await copyFile(new URL(`../../${file}`, import.meta.url), join(root, file));
  }
  const browser = { ...pin.browser };
  for (const role of ["descriptor", "matcher"] as const) {
    const data = Buffer.from(role);
    browser[role] = { ...browser[role], bytes: data.length, sha256: createHash("sha256").update(data).digest("hex") };
    await writeFile(join(root, ".flexglue", "models", browser[role].name), data);
  }
  await writeFile(join(root, "models/flexglue.json"), JSON.stringify({ ...pin, browser }));
  const run = (includeModels: boolean) => exec(process.execPath, [join(root, "scripts", scripts[0])], {
    cwd: root,
    env: { ...process.env, PIECESPOT_BUNDLE_MODELS: includeModels ? "1" : "", PIECESPOT_MODELS_URL: "", PIECESPOT_MODELS_TOKEN: "", VERCEL: "1" },
  });
  return { root, browser, run };
}

test("l’export statique inclut les deux fichiers vérifiés, le manifeste et les licences sur demande", async (t) => {
  const { root, browser, run } = await buildFixture(t);
  await run(false);
  assert.deepEqual(await readdir(join(root, "out")), []);
  await run(true);
  const destination = join(root, "out/models");
  assert.deepEqual((await readdir(destination)).sort(), [
    "flexglue-mobile.json", browser.descriptor.name, browser.matcher.name, ...licenses,
  ].sort());
  const manifest = JSON.parse(await readFile(join(destination, "flexglue-mobile.json"), "utf8"));
  assert.deepEqual(manifest, { ...browser, commit: pin.commit, checkpointSha256: pin.checkpoint.sha256 });
  assert.equal(await readFile(join(destination, browser.descriptor.name), "utf8"), "descriptor");
});

test("un fichier de poids corrompu ne laisse aucun manifeste ni export partiel", async (t) => {
  const { root, browser, run } = await buildFixture(t);
  await writeFile(join(root, ".flexglue/models", browser.matcher.name), "xxxxxxx");
  await assert.rejects(run(true), /SHA256 inattendu/);
  assert.deepEqual(await readdir(join(root, "out")), []);
});
