import { readFile } from "node:fs/promises";
import { expect, type Locator, type Page, type TestInfo } from "@playwright/test";
import pin from "../../models/flexglue.json" with { type: "json" };
import { test } from "./real-browser";
import type { SearchResult, WorkerReply } from "../../src/flexglue/protocol";
import { makePhoto, makeRepeatedReference, referencePath } from "./photos";

type ObservedPage = Window & { flexglueResults?: SearchResult[]; downloads?: number[] };

async function observeSearch(page: Page) {
  await page.addInitScript(() => {
    const results: SearchResult[] = [];
    const downloads: number[] = [];
    (window as ObservedPage).flexglueResults = results;
    (window as ObservedPage).downloads = downloads;
    window.Worker = class extends Worker {
      constructor(url: string | URL, options?: WorkerOptions) {
        super(url, options);
        this.addEventListener("message", ({ data }: MessageEvent<WorkerReply>) => {
          if (data.event === "result") results.push(data.result);
          if (data.event === "progress" && data.progress.stage === "download" && data.progress.bytes === data.progress.total) {
            downloads.push(data.progress.bytes);
          }
        });
      }
    };
  });
}

async function importReference(page: Page, path = referencePath) {
  await expect(page.getByRole("button", { name: "Importer l’image" })).toBeEnabled();
  await page.locator("#reference-input").setInputFiles({ name: "puzzle.jpg", mimeType: "image/jpeg", buffer: await readFile(path) });
  await expect(page.getByAltText("Image de référence du puzzle")).toHaveAttribute("src", /^blob:/);
}

async function checkPose(overlay: Locator, width: number, height: number, expected: {
  x: number; y: number; width: number; angle: number; magnification: number;
}) {
  const pose = await overlay.evaluate((image: HTMLImageElement, size) => {
    const style = image.parentElement!.style;
    return {
      x: parseFloat(style.left) * size.width / 100,
      y: parseFloat(style.top) * size.height / 100,
      angle: Number(style.transform.match(/rotate\(([-.0-9]+)rad\)/)?.[1]),
      scale: (parseFloat(style.width) * size.width / 100) / Number(image.getAttribute("width")),
    };
  }, { width, height });
  expect(Math.hypot(pose.x - expected.x, pose.y - expected.y)).toBeLessThan(expected.width * 0.14);
  expect(Math.abs(pose.angle + expected.angle)).toBeLessThan(0.28);
  expect(Math.abs(pose.scale * expected.magnification - 1)).toBeLessThan(0.22);
  return pose;
}

async function searchPhoto(page: Page, photo: Awaited<ReturnType<typeof makePhoto>>, info: TestInfo, label: string, cold = true) {
  const started = await page.evaluate(() => performance.now());
  await page.locator("#piece-input").setInputFiles(photo);
  await expect(page.getByAltText("Pièce détourée")).toHaveAttribute("src", /^blob:/);
  if (cold) {
    const loaded = await page.evaluate(() => performance.getEntriesByType("resource").some(({ name }) => /\/models\/|\/inference\//.test(name)));
    expect(loaded, "Chargement à la demande du moteur").toBe(false);
  }
  const search = await page.evaluate(() => performance.now());
  await page.getByRole("button", { name: "Rechercher sur le puzzle" }).click();
  const overlay = page.getByAltText("Emplacement proposé");
  const notice = page.getByRole("complementary").getByRole("alert");
  const outcome = overlay.or(page.getByText("Aucun emplacement trouvé", { exact: true })).or(notice);
  await expect(outcome).toBeVisible({ timeout: 245_000 });
  const ended = await page.evaluate(async () => {
    const image = document.querySelector<HTMLImageElement>('img[alt="Emplacement proposé"]');
    if (image) {
      await image.decode();
      await Promise.all(image.parentElement!.getAnimations().map((animation) => animation.finished));
    }
    await new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
    return performance.now();
  });
  const time = { photoToResultMs: Math.round(ended - started), searchToResultMs: Math.round(ended - search) };
  console.log(label, JSON.stringify(time));
  await info.attach(`${label}.json`, { body: JSON.stringify(time), contentType: "application/json" });
  if (info.project.name === "android-usb" || process.env.FLEXGLUE_PERF_GATE === "1") {
    expect(time.photoToResultMs, "Photo importée → résultat affiché").toBeLessThan(60_000);
  }
  return { overlay, outcome };
}

test("Berlin, vraie inférence ONNX Runtime Web à froid et à chaud", async ({ workbench: { page, origin } }, info) => {
  test.setTimeout(300_000);
  const requested = process.env.FLEXGLUE_VARIANT;
  const variant = requested === "official" || requested === "reference256" ? requested : "browser";
  const backend = process.env.FLEXGLUE_BACKEND === "webgpu" ? "webgpu" : "wasm";
  await page.goto(origin);
  const probe = await page.evaluate(async (path) => {
    const probeModule: typeof import("./flexglue-probe") = await import(path);
    return { ...await probeModule.adapter(), isolated: crossOriginIsolated, userAgent: navigator.userAgent };
  }, "/probe.mjs");
  console.log("Chromium", probe);
  const result = await page.evaluate(async ({ path, backend, variant }) => {
    const probeModule: typeof import("./flexglue-probe") = await import(path);
    return await probeModule.berlin(backend, variant);
  }, { path: "/probe.mjs", backend, variant } as const);
  console.log("Berlin", JSON.stringify(result));
  await info.attach("berlin.json", { body: JSON.stringify(result), contentType: "application/json" });
  expect(result.coldPairs).toBeGreaterThanOrEqual(10);
  expect(result.warmPairs).toBe(result.coldPairs);
  expect(result.covisibility).toBeGreaterThan(0.1);
});

test("le vrai moteur retrouve un motif répété à partir d’une pièce légèrement oblique", async ({ workbench: { page, origin } }, info) => {
  test.setTimeout(270_000);
  await page.goto(origin);
  await expect(page.getByRole("button", { name: "Importer l’image" })).toBeEnabled();
  await page.locator("#reference-input").setInputFiles(await makeRepeatedReference(page));
  await expect(page.getByAltText("Image de référence du puzzle")).toHaveAttribute("src", /^blob:/);
  const { overlay, outcome } = await searchPhoto(page, await makePhoto(page, { perspective: 0.10 }), info, "motif");
  if (!await overlay.count()) throw new Error(await outcome.innerText());

  const centers = [[220, 320], [420, 520], [540, 740]];
  const seen = new Set<number>();
  const next = page.getByRole("button", { name: "Suivant" });
  for (let i = 0; i < 8; i++) {
    const [x, y] = await overlay.evaluate((image: HTMLImageElement) => [
      parseFloat(image.parentElement!.style.left) * 750 / 100, parseFloat(image.parentElement!.style.top) * 1000 / 100,
    ]);
    const closest = centers.findIndex(([cx, cy]) => Math.hypot(x - cx, y - cy) < 20);
    const uncertain = await page.getByText("Très incertain", { exact: true }).isVisible();
    console.log("Motif", { x, y, closest, uncertain });
    if (!uncertain) expect(closest).toBeGreaterThanOrEqual(0);
    if (closest >= 0) seen.add(closest);
    if (!await next.isVisible() || !await next.isEnabled()) break;
    await next.click();
  }
  expect(seen.size).toBe(centers.length);
});

test("l’atelier place deux pièces tournées à des échelles différentes avec le vrai worker", async ({ workbench: { page, origin } }, info) => {
  test.setTimeout(520_000);
  const requests: string[] = [];
  page.on("request", (request) => requests.push(`${request.method()} ${request.url()}`));
  await observeSearch(page);
  await page.goto(origin);
  await importReference(page);
  const cases = [
    { x: 420, y: 520, width: 148, height: 118, angle: -0.48, magnification: 1.35 },
    { x: 220, y: 302, width: 76, height: 57, angle: 0.31, magnification: 2.05 },
  ];
  for (const [index, expected] of cases.entries()) {
    if (index === 0) expect(requests.some((url) => /\/models\/|\/inference\//.test(url))).toBe(false);
    const { overlay, outcome } = await searchPhoto(page, await makePhoto(page, expected), info, `pose-${index + 1}`, index === 0);
    const report = await page.evaluate((i) => (window as ObservedPage).flexglueResults?.[i], index);
    console.log("Pièce", index + 1, JSON.stringify(report));
    if (!await overlay.count()) throw new Error(await outcome.innerText());
    if (!report) throw new Error("Résultat du worker indisponible.");
    await checkPose(overlay, 750, 1000, expected);
    await page.screenshot({ path: info.outputPath(`atelier-flexglue-${index + 1}.png`), fullPage: true, animations: "disabled" });
    await info.attach(`worker-${index + 1}.json`, { body: JSON.stringify(report), contentType: "application/json" });
    expect(await page.evaluate(() => (window as ObservedPage).downloads)).toEqual([pin.browser.descriptor.bytes + pin.browser.matcher.bytes]);
    expect(report.searchedViews).toBe(5);
    expect(report.cachedViews).toBe(index === 0 ? 0 : 5);
    await page.getByRole("button", { name: "Confirmer la pose" }).click();
    await expect(page.getByAltText("Pièce confirmée")).toHaveCount(index + 1);
  }
  await expect(page.getByText("2 pièces confirmées", { exact: true })).toBeVisible();
  expect(requests.every((url) => url.startsWith(`GET ${new URL(page.url()).origin}/`) || url.startsWith("GET blob:"))).toBe(true);
});

test("la recherche ciblée retrouve un petit détail tourné avec les vrais modèles", async ({ workbench: { page, origin } }, info) => {
  test.setTimeout(270_000);
  await observeSearch(page);
  await page.goto(origin);
  await importReference(page);
  const expected = { x: 213, y: 161, width: 53, height: 40, angle: -0.41, magnification: 2.9, brightness: 0.84 };
  const { overlay } = await searchPhoto(page, await makePhoto(page, expected), info, "petit-detail");
  const report = await page.evaluate(() => (window as ObservedPage).flexglueResults?.[0]);
  await expect(overlay).toBeVisible();
  expect(report?.searchedViews).toBeGreaterThan(5);
  expect(report?.searchedViews).toBeLessThanOrEqual(9);
  expect(report?.timings.focusMs).toBeGreaterThan(0);
  console.log("Pose petit détail", JSON.stringify(await checkPose(overlay, 750, 1000, expected)));
});

test("une pièce provenant d’une autre image ne donne aucune pose vérifiée", async ({ workbench: { page, origin } }, info) => {
  test.setTimeout(270_000);
  await observeSearch(page);
  await page.goto(origin);
  await importReference(page);
  const photo = await makePhoto(page, { x: 440, y: 310 }, ".flexglue/fixtures/berlin2.jpg");
  const { overlay } = await searchPhoto(page, photo, info, "hors-puzzle");
  const report = await page.evaluate(() => (window as ObservedPage).flexglueResults?.[0]);
  if (!report) throw new Error("Résultat du worker indisponible.");
  expect(report.candidates.every(({ uncertain }) => uncertain)).toBe(true);
  if (report.candidates.length) {
    await expect(overlay).toBeVisible();
    await expect(page.getByText("Très incertain", { exact: true })).toBeVisible();
  } else {
    await expect(page.getByText("Aucun emplacement trouvé", { exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "Placer à la main" })).toBeVisible();
  }
});

test("la pièce d’une autre référence conserve sa pose sous une lumière plus faible", async ({ workbench: { page, origin } }, info) => {
  test.setTimeout(270_000);
  const path = ".flexglue/fixtures/berlin2.jpg";
  const expected = { x: 590, y: 340, width: 144, height: 104, angle: 0.73, magnification: 1.4, brightness: 0.78 };
  await page.goto(origin);
  await importReference(page, path);
  const { overlay } = await searchPhoto(page, await makePhoto(page, expected, path), info, "seconde-reference");
  await expect(overlay).toBeVisible();
  console.log("Pose Berlin", JSON.stringify(await checkPose(overlay, 960, 640, expected)));
});
