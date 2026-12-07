import { readFile } from "node:fs/promises";
import { expect } from "@playwright/test";
import type { Pose } from "../../src/types";
import type { SearchResult, WorkerReply } from "../../src/flexglue/protocol";
import { matchingCorpus, type CorpusSample } from "./matching-corpus";
import { makePhoto } from "./photos";
import { test } from "./real-browser";

type ObservedPage = Window & { corpusResults?: SearchResult[] };
type Measurement = {
  sample: string;
  expectedAbstention: boolean;
  correctRank: number;
  wrongCandidates: number;
  verifiedWrongCandidates: number;
  candidates: SearchResult["candidates"];
  views: number;
  focusMs: number;
  ms: number;
};

function nearTruth(pose: Pose, photo: CorpusSample["photo"]) {
  const angle = pose.angle + photo.angle;
  return Math.hypot(pose.x - photo.x, pose.y - photo.y) <= Math.max(6, Math.max(photo.width, photo.height + 22) * 0.15)
    && Math.abs(Math.atan2(Math.sin(angle), Math.cos(angle))) <= 0.28
    && Math.abs(pose.scale * photo.magnification - 1) <= 0.22;
}

for (const scene of matchingCorpus) {
  test(`corpus ${scene.name}`, async ({ workbench: { page, origin } }, info) => {
    test.setTimeout(300_000);
    const alternateWorker = process.env.FLEXGLUE_CORPUS_WORKER;
    if (alternateWorker) {
      await page.route("**/inference/flexglue-worker.mjs", async (route) => {
        const response = await route.fetch();
        await route.fulfill({ response, path: alternateWorker });
      });
    }
    const unexpectedRequests: string[] = [];
    page.on("request", (request) => {
      const url = new URL(request.url());
      if (request.method() !== "GET" || (url.origin !== origin && url.protocol !== "data:")) {
        unexpectedRequests.push(`${request.method()} ${request.url()}`);
      }
    });
    await page.addInitScript(() => {
      const results: SearchResult[] = [];
      (window as ObservedPage).corpusResults = results;
      window.Worker = class extends Worker {
        constructor(url: string | URL, options?: WorkerOptions) {
          super(url, options);
          this.addEventListener("message", ({ data }: MessageEvent<WorkerReply>) => {
            if (data.event === "result") results.push(data.result);
          });
        }
      };
    });

    await page.goto(origin);
    await expect(page.getByRole("button", { name: "Importer l’image" })).toBeEnabled();
    await page.locator("#reference-input").setInputFiles({ name: "puzzle.jpg", mimeType: "image/jpeg", buffer: await readFile(scene.reference) });
    await expect(page.getByAltText("Image de référence du puzzle")).toHaveAttribute("src", /^blob:/);
    const search = page.getByRole("button", { name: "Rechercher sur le puzzle" });
    const overlay = page.getByAltText("Emplacement proposé", { exact: true });
    const abstention = page.getByText("Aucun emplacement trouvé", { exact: true });
    const error = page.getByRole("complementary").getByRole("alert");
    const requested = process.env.FLEXGLUE_CORPUS_SAMPLE?.split(",").map(Number);
    const measurements: Measurement[] = [];
    for (const [index, sample] of scene.samples.entries()) {
      if (requested && !requested.includes(index + 1)) continue;
      const file = await makePhoto(page, sample.photo, sample.source ?? scene.reference);
      await page.locator("#piece-input").setInputFiles(file);
      await expect(search).toBeEnabled();
      const time = Date.now();
      await search.click();
      await expect(overlay.or(abstention).or(error)).toBeVisible({ timeout: 240_000 });
      if (await error.isVisible()) throw new Error(await error.innerText());
      const result: SearchResult | undefined = await page.evaluate(
        (i) => (window as ObservedPage).corpusResults?.[i], measurements.length,
      );
      if (!result) throw new Error("Résultat du worker indisponible.");
      await expect(result.candidates.length ? overlay : abstention).toBeVisible();
      const correctRank = sample.abstain ? 0 : result.candidates.findIndex(({ pose }) => nearTruth(pose, sample.photo)) + 1;
      const wrong = result.candidates.filter(({ pose }) => sample.abstain || !nearTruth(pose, sample.photo));
      const verifiedWrongCandidates = wrong.filter(({ uncertain }) => !uncertain).length;
      const row = { sample: sample.name, expectedAbstention: !!sample.abstain, correctRank, wrongCandidates: wrong.length, verifiedWrongCandidates,
        candidates: result.candidates, views: result.searchedViews, focusMs: result.timings.focusMs ?? 0, ms: Date.now() - time };
      measurements.push(row);
      console.log(JSON.stringify({ scene: scene.name, ...row }));
      if (!alternateWorker) {
        expect.soft(row.views, `${sample.name} · budget de comparaisons`).toBeLessThanOrEqual(9);
        expect.soft(result.candidates.length, `${sample.name} · nombre de propositions`).toBeLessThanOrEqual(8);
        expect.soft(verifiedWrongCandidates, `${sample.name} · propositions erronées sans libellé d’incertitude`).toBe(0);
        if (result.candidates[0]?.uncertain) await expect(page.getByText("Très incertain", { exact: true })).toBeVisible();
        if (!sample.abstain) expect.soft(correctRank, `${sample.name} · rang de la pose attendue`).toBe(1);
      }
    }
    expect(measurements.length).toBeGreaterThan(0);
    expect(unexpectedRequests).toEqual([]);
    await info.attach("mesures.json", { body: JSON.stringify(measurements, null, 2), contentType: "application/json" });
  });
}
