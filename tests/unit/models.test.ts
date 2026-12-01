import assert from "node:assert/strict";
import { test } from "node:test";
import pin from "../../models/flexglue.json";
import { browserModels, MissingModel, readModelBytes } from "../../src/flexglue/models";

test("seul le profil quantifié épinglé est accepté par le navigateur", async (t) => {
  const manifest = { ...pin.browser, commit: pin.commit, checkpointSha256: pin.checkpoint.sha256 };
  let body: unknown = manifest;
  t.mock.method(globalThis, "fetch", (url: URL) => {
    assert.equal(url.pathname, "/models/flexglue-mobile.json");
    return Promise.resolve(Response.json(body));
  });
  const url = new URL("https://example.test/models/");
  assert.deepEqual(await browserModels(url), {
    side: pin.browser.side, descriptor: pin.browser.descriptor, matcher: pin.browser.matcher,
  });
  for (const change of [{ profile: "fp32" }, { side: 512 }, { layers: 0 }, { checkpointSha256: "" },
    { matcher: { ...manifest.matcher, sha256: "0".repeat(64) } },
    { descriptor: { ...manifest.descriptor, bytes: 32 } }]) {
    body = { ...manifest, ...change };
    await assert.rejects(browserModels(url), MissingModel);
  }
});

test("compte les octets décodés et contrôle leur empreinte avant l’inférence", async (t) => {
  const url = new URL("https://example.test/models/");
  const asset = { name: "exemple.onnx", bytes: 3, sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" };
  let data = "abc";
  t.mock.method(globalThis, "fetch", () => new Response(new TextEncoder().encode(data), {
    headers: { "content-length": "7", "content-encoding": "br" },
  }));
  const received: number[] = [];
  assert.deepEqual(await readModelBytes(asset, url, (n) => received.push(n)), new Uint8Array([97, 98, 99]));
  assert.equal(received.at(-1), 3);
  for (data of ["ab", "abd", "abcd"]) await assert.rejects(readModelBytes(asset, url, () => {}), MissingModel);
});

test("annule le flux si des données suivent la taille annoncée", async (t) => {
  let cancelled = false;
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new Uint8Array(3));
      controller.enqueue(new Uint8Array(1));
    },
    cancel() { cancelled = true; },
  });
  t.mock.method(globalThis, "fetch", () => new Response(stream));
  const asset = { name: "exemple.onnx", bytes: 3, sha256: "0".repeat(64) };
  await assert.rejects(readModelBytes(asset, new URL("https://example.test/"), () => {}), MissingModel);
  assert.equal(cancelled, true);
});
