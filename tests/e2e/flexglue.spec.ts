import { expect, test } from "@playwright/test";
import type { SearchResult, WorkerReply } from "../../src/flexglue/protocol";
import { makePhoto, makeRepeatedReference, referencePath } from "./photos";

type ObservedPage = Window & { flexglueResults?: SearchResult[] };

test("Berlin, vraie inférence ONNX Runtime Web à froid et à chaud", async ({ page }) => {
  test.setTimeout(300_000);
  const variant = process.env.FLEXGLUE_VARIANT === "official" ? "official" : "browser";
  const backend = process.env.FLEXGLUE_BACKEND === "webgpu" ? "webgpu" : "wasm";
  await page.goto("/");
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
  expect(result.coldPairs).toBeGreaterThanOrEqual(10);
  expect(result.warmPairs).toBe(result.coldPairs);
  expect(result.covisibility).toBeGreaterThan(0.1);
});

test("le vrai moteur retrouve un motif répété à partir d’une pièce légèrement oblique", async ({ page }) => {
  test.setTimeout(270_000);
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Importer l’image" })).toBeEnabled();
  await page.locator("#reference-input").setInputFiles(await makeRepeatedReference(page));
  await expect(page.getByAltText("Image de référence du puzzle")).toHaveAttribute("src", /^blob:/);
  await page.locator("#piece-input").setInputFiles(await makePhoto(page, { perspective: 0.10 }));
  await page.getByRole("button", { name: "Rechercher sur le puzzle" }).click();
  const overlay = page.getByAltText("Emplacement proposé");
  const outcome = overlay.or(page.getByText(/Aucun emplacement trouvé|FlexGlue n’a pas pu|fichiers FlexGlue|temps disponible/));
  await expect(outcome).toBeVisible({ timeout: 245_000 });
  if (!await overlay.count()) throw new Error(await outcome.innerText());

  const centers = [[220, 320], [420, 520], [540, 740]];
  const seen = new Set<number>();
  const next = page.getByRole("button", { name: "Suivant" });
  for (let i = 0; i < centers.length; i++) {
    const [x, y] = await overlay.evaluate((image: HTMLImageElement) => [
      parseFloat(image.style.left) * 750 / 100, parseFloat(image.style.top) * 1000 / 100,
    ]);
    const closest = centers.findIndex(([cx, cy]) => Math.hypot(x - cx, y - cy) < 20);
    console.log("Motif", { x, y, closest });
    expect(closest).toBeGreaterThanOrEqual(0);
    seen.add(closest);
    if (!await next.isVisible() || !await next.isEnabled()) break;
    await next.click();
  }
  expect(seen.size).toBeGreaterThanOrEqual(2);
});

test("l’atelier place deux pièces tournées à des échelles différentes avec le vrai worker", async ({ page }, info) => {
  test.setTimeout(520_000);
  const requests: string[] = [];
  page.context().on("request", (request) => requests.push(`${request.method()} ${request.url()}`));
  await page.addInitScript(() => {
    const results: SearchResult[] = [];
    (window as ObservedPage).flexglueResults = results;
    window.Worker = class extends Worker {
      constructor(url: string | URL, options?: WorkerOptions) {
        super(url, options);
        this.addEventListener("message", ({ data }: MessageEvent<WorkerReply>) => {
          if (data.event === "result") results.push(data.result);
        });
      }
    };
  });
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Importer l’image" })).toBeEnabled();
  await page.locator("#reference-input").setInputFiles(referencePath);
  await expect(page.getByAltText("Image de référence du puzzle")).toHaveAttribute("src", /^blob:/);
  const cases = [
    { x: 420, y: 520, width: 148, height: 118, angle: -0.48, magnification: 1.35 },
    { x: 220, y: 302, width: 76, height: 57, angle: 0.31, magnification: 2.05 },
  ];
  for (const [index, expected] of cases.entries()) {
    await page.locator("#piece-input").setInputFiles(await makePhoto(page, expected));
    await expect(page.getByAltText("Pièce détourée")).toHaveAttribute("src", /^blob:/);
    if (index === 0) expect(requests.some((url) => /\/models\/|\/inference\//.test(url))).toBe(false);
    await page.getByRole("button", { name: "Rechercher sur le puzzle" }).click();
    const overlay = page.getByAltText("Emplacement proposé");
    const outcome = overlay.or(page.getByText(/Aucun emplacement trouvé|FlexGlue n’a pas pu|fichiers FlexGlue|temps disponible/));
    await expect(outcome).toBeVisible({ timeout: 245_000 });
    const report = await page.evaluate((i) => (window as ObservedPage).flexglueResults?.[i], index);
    console.log("Pièce", index + 1, JSON.stringify(report));
    if (!await overlay.count()) throw new Error(await outcome.innerText());
    if (!report) throw new Error("Résultat du worker indisponible.");
    const pose = await overlay.evaluate((image: HTMLImageElement) => ({
      x: parseFloat(image.style.left) * 750 / 100,
      y: parseFloat(image.style.top) * 1000 / 100,
      angle: Number(image.style.transform.match(/rotate\(([-.0-9]+)rad\)/)?.[1]),
      scale: (parseFloat(image.style.width) * 750 / 100) / Number(image.getAttribute("width")),
    }));
    await page.screenshot({ path: info.outputPath(`atelier-flexglue-${index + 1}.png`), fullPage: true, animations: "disabled" });
    expect(report.searchedViews).toBe(5);
    expect(report.cachedViews).toBe(index === 0 ? 0 : 5);
    expect(Math.hypot(pose.x - expected.x, pose.y - expected.y)).toBeLessThan(expected.width * 0.14);
    expect(Math.abs(pose.angle + expected.angle)).toBeLessThan(0.28);
    expect(Math.abs(pose.scale * expected.magnification - 1)).toBeLessThan(0.22);
    await page.getByRole("button", { name: "Confirmer la pose" }).click();
    await expect(page.getByAltText("Pièce confirmée")).toHaveCount(index + 1);
  }
  await expect(page.getByText("2 pièces confirmées", { exact: true })).toBeVisible();
  expect(requests.every((url) => url.startsWith(`GET ${new URL(page.url()).origin}/`) || url.startsWith("GET blob:"))).toBe(true);
});
