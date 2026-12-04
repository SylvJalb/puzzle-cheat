import { expect, test, type Page } from "@playwright/test";
import { makePhoto, referencePath } from "./photos";

const fixture = [
  { pose: { x: 290, y: 430, scale: 0.62, angle: -0.5 }, inliers: 17, rmse: 1, quality: 12 },
  { pose: { x: 512, y: 650, scale: 0.6, angle: 0.36 }, inliers: 14, rmse: 1.1, quality: 10 },
];

async function workerFixture(page: Page, candidates = fixture, delay = 80) {
  await page.route("**/inference/flexglue-worker.mjs", (route) => route.fulfill({
    contentType: "text/javascript",
    headers: {
      "Cross-Origin-Embedder-Policy": "require-corp",
      "Cross-Origin-Resource-Policy": "same-origin",
    },
    body: `
      self.onmessage = ({ data: { id } }) => {
        self.postMessage({ id, event: "progress", progress: { stage: "download", bytes: 1900000, total: 69275267 } });
        setTimeout(() => self.postMessage({ id, event: "result", result: { candidates: ${JSON.stringify(candidates)} } }), ${delay});
      };
    `,
  }));
}

test("détourage réel, navigation des poses simulées, confirmation et restauration sans upload", async ({ page }, info) => {
  const requests: string[] = [];
  const errors: string[] = [];
  page.context().on("request", (request) => requests.push(`${request.method()} ${request.url()}`));
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => { if (message.type() === "error") errors.push(message.text()); });
  await workerFixture(page);
  await page.goto("/");
  await expect(page).toHaveTitle("PieceSpot");
  await expect(page.getByText("PieceSpot", { exact: true })).toBeVisible();
  await expect(page.locator('link[rel="canonical"]')).toHaveAttribute("href", /^https:\/\/piecespot\.com\/?$/);
  await expect(page.getByRole("button", { name: "Importer l’image" })).toBeEnabled();
  await page.screenshot({ path: info.outputPath("atelier-vide.png"), fullPage: true });

  await page.locator("#reference-input").setInputFiles(referencePath);
  const reference = page.getByAltText("Image de référence du puzzle");
  await expect(reference).toBeVisible();
  await expect(reference).toHaveAttribute("src", /^blob:/);
  await page.locator("#piece-input").setInputFiles(await makePhoto(page));
  await expect(page.getByAltText("Photo de la pièce")).toHaveAttribute("src", /^blob:/);
  const cutout = page.getByAltText("Pièce détourée");
  await expect(cutout).toHaveAttribute("src", /^blob:/);
  await expect(page.locator("body")).not.toContainText(/FlexGlue|ONNX|WASM|Puzzle Cheat/i);
  const alpha = await cutout.evaluate(async (element: HTMLImageElement) => {
    await element.decode();
    const canvas = new OffscreenCanvas(element.naturalWidth, element.naturalHeight);
    const ctx = canvas.getContext("2d")!;
    ctx.drawImage(element, 0, 0);
    return [ctx.getImageData(0, 0, 1, 1).data[3], ctx.getImageData(canvas.width / 2, canvas.height / 2, 1, 1).data[3]];
  });
  expect(alpha).toEqual([0, 255]);
  expect(requests.some((url) => /\/models\/|\/inference\//.test(url))).toBe(false);
  await page.getByRole("button", { name: "Rechercher sur le puzzle" }).click();
  await expect(page.getByText("Emplacement 1 sur 2")).toBeVisible();
  const previous = page.getByRole("button", { name: "Précédent" });
  const next = page.getByRole("button", { name: "Suivant" });
  const overlay = page.getByAltText("Emplacement proposé");
  await expect(previous).toBeDisabled();
  await expect(overlay).toHaveAttribute("style", /rotate\(-0.5rad\)/);
  await expect(page.getByAltText("Pièce confirmée")).toHaveCount(0);
  if (info.project.name === "mobile") {
    expect(await overlay.evaluate((image) => image.getAnimations().length)).toBe(0);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  }
  await next.focus();
  await next.press("Enter");
  await expect(page.getByText("Emplacement 2 sur 2")).toBeVisible();
  await expect(next).toBeDisabled();
  await expect(overlay).toHaveAttribute("style", /rotate\(0.36rad\)/);
  await previous.click();
  await expect(page.getByText("Emplacement 1 sur 2")).toBeVisible();
  await page.screenshot({ path: info.outputPath("atelier-candidat.png"), fullPage: true, animations: "disabled" });

  await page.getByRole("button", { name: "Confirmer la pose" }).click();
  await expect(page.getByText("1 pièce confirmée", { exact: true })).toBeVisible();
  await page.reload();
  await expect(page.getByText("1 pièce confirmée", { exact: true })).toBeVisible();
  await expect(page.getByAltText("Pièce confirmée")).toHaveAttribute("style", /rotate\(-0.5rad\)/);
  expect(requests.every((url) => url.startsWith(`GET ${new URL(page.url()).origin}/`) || url.startsWith("GET blob:"))).toBe(true);
  expect(errors).toEqual([]);
});

test("seule une nouvelle image valide et confirmée remplace le puzzle", async ({ page }) => {
  await workerFixture(page, fixture.slice(0, 1));
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Importer l’image" })).toBeEnabled();
  await page.locator("#reference-input").setInputFiles(referencePath);
  await expect(page.getByAltText("Image de référence du puzzle")).toBeVisible();
  await page.locator("#piece-input").setInputFiles(await makePhoto(page));
  await page.getByRole("button", { name: "Rechercher sur le puzzle" }).click();
  await page.getByRole("button", { name: "Confirmer la pose" }).click();
  await expect(page.getByText("1 pièce confirmée", { exact: true })).toBeVisible();

  const newPuzzle = page.getByRole("button", { name: "Nouveau puzzle" });
  await newPuzzle.click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.getByRole("button", { name: "Annuler" }).click();
  await expect(page.getByText("1 pièce confirmée", { exact: true })).toBeVisible();
  await newPuzzle.click();
  const invalid = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Choisir une image" }).click();
  await (await invalid).setFiles({ name: "illisible.jpg", mimeType: "image/jpeg", buffer: Buffer.from("bad") });
  await expect(page.getByText("Impossible de lire cette image", { exact: false })).toBeVisible();
  await expect(page.getByText("1 pièce confirmée", { exact: true })).toBeVisible();
  await newPuzzle.click();
  const valid = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Choisir une image" }).click();
  await (await valid).setFiles(referencePath);
  await expect(page.getByAltText("Pièce confirmée")).toHaveCount(0);
  await page.reload();
  await expect(page.getByAltText("Image de référence du puzzle")).toBeVisible();
  await expect(page.getByText("0 pièce confirmée", { exact: true })).toBeVisible();
});

test("permet une autre photo après un résultat vide, un détourage raté ou un arrêt", async ({ page }) => {
  await workerFixture(page, [], 700);
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Importer l’image" })).toBeEnabled();
  await page.locator("#reference-input").setInputFiles(referencePath);
  await expect(page.getByAltText("Image de référence du puzzle")).toBeVisible();
  await page.locator("#piece-input").setInputFiles(await makePhoto(page, { empty: true }));
  await expect(page.getByText("La pièce se distingue mal du fond.", { exact: false })).toBeVisible();
  await page.locator("#piece-input").setInputFiles(await makePhoto(page));
  const search = page.getByRole("button", { name: "Rechercher sur le puzzle" });
  await search.click();
  await expect(page.getByRole("progressbar", { name: "Chargement de la recherche" })).toHaveAttribute("value", "1900000");
  await page.getByRole("button", { name: "Arrêter la recherche" }).click();
  await expect(page.getByText("Recherche arrêtée.")).toBeVisible();
  await search.click();
  await expect(page.getByText("Aucun emplacement trouvé")).toBeVisible();
  await expect(page.getByRole("button", { name: "Nouvelle photo" })).toBeEnabled();
  await page.locator("#piece-input").setInputFiles(await makePhoto(page, { angle: 0.34 }));
  await expect(search).toBeEnabled();
});

test("les détails d’une recherche indisponible restent dans la console", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (message) => { if (message.type() === "error") errors.push(message.text()); });
  await page.context().route("**/models/flexglue-mobile.json", (route) => route.fulfill({ status: 404 }));
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Importer l’image" })).toBeEnabled();
  await page.locator("#reference-input").setInputFiles(referencePath);
  await expect(page.getByAltText("Image de référence du puzzle")).toBeVisible();
  await page.locator("#piece-input").setInputFiles(await makePhoto(page));
  const search = page.getByRole("button", { name: "Rechercher sur le puzzle" });
  await search.click();
  const notice = page.getByRole("complementary").getByRole("alert");
  await expect(notice).toHaveText("La recherche est momentanément indisponible. Réessayez un peu plus tard.");
  await expect.poll(() => errors.join("\n")).toMatch(/\[PieceSpot\] Recherche.*flexglue-mobile\.json.*HTTP 404/is);
  await expect(page.locator("body")).not.toContainText(/FlexGlue|ONNX|WASM|HTTP 404|manifeste/i);
  await expect(page.getByAltText("Pièce détourée")).toBeVisible();

  await workerFixture(page, fixture.slice(0, 1));
  await search.click();
  await expect(page.getByAltText("Emplacement proposé")).toBeVisible();
  await expect(notice).toHaveCount(0);
});
