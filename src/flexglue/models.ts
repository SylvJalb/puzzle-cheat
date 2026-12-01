import pin from "../../models/flexglue.json";

type Model = typeof pin.descriptor;
export type ModelBundle = { descriptor: Model; matcher: Model; side: number };
export const officialModels: ModelBundle = { descriptor: pin.descriptor, matcher: pin.matcher, side: 512 };
export class MissingModel extends Error {}

export async function browserModels(directory: URL): Promise<ModelBundle> {
  const response = await fetch(new URL("flexglue-web256.json", directory), { redirect: "error", credentials: "same-origin" });
  if (!response.ok) throw new MissingModel(`Manifeste FlexGlue (HTTP ${response.status})`);
  const manifest: (Partial<ModelBundle> & { commit?: string; checkpointSha256?: string }) | null =
    await response.json().catch(() => null);
  const valid = (model: Model | undefined, name: string, maximum: number): model is Model => model?.name === name
    && Number.isSafeInteger(model.bytes) && model.bytes > 0 && model.bytes <= maximum
    && /^[a-f0-9]{64}$/.test(model.sha256);
  if (!manifest || manifest.commit !== pin.commit || manifest.checkpointSha256 !== pin.checkpoint.sha256
    || manifest.side !== pin.browser.side || !valid(manifest.descriptor, pin.browser.descriptor, 380_000_000)
    || !valid(manifest.matcher, pin.browser.matcher, 205_000_000)) {
    throw new MissingModel("Manifeste FlexGlue invalide.");
  }
  return { descriptor: manifest.descriptor, matcher: manifest.matcher, side: manifest.side };
}
