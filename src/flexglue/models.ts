import pin from "../../models/flexglue.json";

type Model = typeof pin.descriptor;
export type ModelBundle = { descriptor: Model; matcher: Model; side: number };
export const officialModels: ModelBundle = { descriptor: pin.descriptor, matcher: pin.matcher, side: 512 };
export class MissingModel extends Error {}

async function fetchModel(url: URL) {
  let response: Response;
  try {
    response = await fetch(url, { redirect: "error", credentials: "same-origin" });
  } catch (error) {
    throw new MissingModel(`${url.pathname} (échec du téléchargement : ${error instanceof Error ? error.message : String(error)})`, { cause: error });
  }
  if (!response.ok) {
    await response.body?.cancel().catch(() => {});
    throw new MissingModel(`${url.pathname} (HTTP ${response.status})`);
  }
  return response;
}

export async function browserModels(directory: URL): Promise<ModelBundle> {
  const url = new URL("flexglue-mobile.json", directory);
  const response = await fetchModel(url);
  const manifest: (Partial<ModelBundle> & { profile?: string; layers?: number; commit?: string; checkpointSha256?: string }) | null =
    await response.json().catch(() => null);
  const expected = pin.browser;
  const same = (model: Model | undefined, asset: Model) => model?.name === asset.name
    && model.bytes === asset.bytes && model.sha256 === asset.sha256;
  if (manifest?.commit !== pin.commit || manifest.checkpointSha256 !== pin.checkpoint.sha256
    || manifest.profile !== expected.profile || manifest.side !== expected.side || manifest.layers !== expected.layers
    || !same(manifest.descriptor, expected.descriptor) || !same(manifest.matcher, expected.matcher)) {
    throw new MissingModel(`${url.pathname} (manifeste invalide)`);
  }
  return { side: expected.side, descriptor: expected.descriptor, matcher: expected.matcher };
}

export async function readModelBytes(model: Model, directory: URL, onBytes: (received: number) => void) {
  const response = await fetchModel(new URL(model.name, directory));
  if (!response.body) throw new MissingModel(`${model.name} (réponse vide)`);
  const length = response.headers.get("content-length");
  if (length && Number(length) !== model.bytes && !response.headers.get("content-encoding")) {
    await response.body.cancel().catch(() => {});
    throw new MissingModel(`${model.name} (taille inattendue)`);
  }
  const reader = response.body.getReader();
  const bytes = new Uint8Array(model.bytes);
  let received = 0;
  let finished = false;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) {
        finished = true;
        break;
      }
      if (received + value.length > bytes.length) throw new MissingModel(`${model.name} (taille inattendue)`);
      bytes.set(value, received);
      received += value.length;
      onBytes(received);
    }
  } finally {
    if (!finished) await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
  if (received !== bytes.length) throw new MissingModel(`${model.name} (fichier incomplet)`);
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  const sha256 = Array.from(digest, (byte) => byte.toString(16).padStart(2, "0")).join("");
  if (sha256 !== model.sha256) throw new MissingModel(`${model.name} (SHA256 inattendu)`);
  return bytes;
}
