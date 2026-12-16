import { expect, test, type Locator, type Page } from "@playwright/test";
import { localeCookieName } from "../../src/i18n/locale";
import type { Point, Proposal } from "../../src/types";
import { makePhoto, referencePath } from "./photos";

const fixture: Proposal[] = [
  { pose: { x: 290, y: 430, scale: 0.62, angle: -0.5 }, inliers: 17, rmse: 1, quality: 12, source: "geometry", uncertain: false },
  { pose: { x: 512, y: 650, scale: 0.6, angle: 0.36 }, correlation: 0.61, source: "visual", uncertain: true },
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

async function center(locator: Locator): Promise<Point> {
  const box = await locator.boundingBox();
  if (!box) throw new Error("Élément du puzzle introuvable.");
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
}

async function drag(page: Page, from: Point, to: Point, mobile: boolean) {
  if (mobile) {
    const cdp = await page.context().newCDPSession(page);
    try {
      await cdp.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [from] });
      await cdp.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [to] });
      await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
    } finally {
      await cdp.detach();
    }
    return;
  }
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move(to.x, to.y, { steps: 4 });
  await page.mouse.up();
}

async function renderedPose(locator: Locator) {
  return locator.evaluate((element: HTMLElement) => ({
    x: parseFloat(element.style.left),
    y: parseFloat(element.style.top),
    width: parseFloat(element.style.width),
    angle: Number(element.style.transform.match(/rotate\(([-.0-9]+)rad\)/)?.[1]),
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
  await expect(page.getByRole("button", { name: "Commencer" })).toBeEnabled();
  await page.screenshot({ path: info.outputPath("accueil.png"), fullPage: true });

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
  const overlay = page.getByRole("group", { name: "Déplacer la pièce" });
  await expect(previous).toBeDisabled();
  await expect(overlay).toHaveAttribute("style", /rotate\(-0.5rad\)/);
  await expect(page.getByText("Très incertain")).toHaveCount(0);
  await expect(page.getByAltText("Pièce confirmée")).toHaveCount(0);
  if (info.project.name === "mobile") {
    expect(await overlay.evaluate((image) => image.getAnimations().length)).toBe(0);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  }
  await next.focus();
  await next.press("Enter");
  await expect(page.getByText("Emplacement 2 sur 2")).toBeVisible();
  await expect(page.getByText("Très incertain")).toBeVisible();
  await expect(next).toBeDisabled();
  await expect(overlay).toHaveAttribute("style", /rotate\(0.36rad\)/);
  await previous.click();
  await expect(page.getByText("Emplacement 1 sur 2")).toBeVisible();
  await page.screenshot({ path: info.outputPath("atelier-candidat.png"), fullPage: true, animations: "disabled" });

  await page.getByRole("button", { name: "Confirmer la pose" }).click();
  await expect(page.getByText("1 pièce confirmée", { exact: true })).toBeVisible();
  await page.reload();
  await expect(page.getByText("1 pièce confirmée", { exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Modifier la pièce 1 sur le puzzle" })).toHaveAttribute("style", /rotate\(-0.5rad\)/);
  await page.getByRole("button", { name: "Pièce 1", exact: true }).click();
  await page.getByRole("button", { name: "Voir les propositions" }).click();
  await next.click();
  await expect(page.getByText("Très incertain")).toBeVisible();
  await expect(overlay).toHaveAttribute("style", /rotate\(0.36rad\)/);
  await page.screenshot({ path: info.outputPath("atelier-propositions.png"), fullPage: true, animations: "disabled" });
  expect(requests.filter((url) => url.includes("/inference/flexglue-worker.mjs"))).toHaveLength(1);
  expect(requests.every((url) => url.startsWith(`GET ${new URL(page.url()).origin}/`) || url.startsWith("GET blob:"))).toBe(true);
  expect(errors).toEqual([]);
});

test("ajuste la pose, reprend les brouillons et réenregistre une pièce sans doublon", async ({ page }, info) => {
  await workerFixture(page);
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Commencer" })).toBeEnabled();
  await page.locator("#reference-input").setInputFiles(referencePath);
  await expect(page.getByAltText("Image de référence du puzzle")).toBeVisible();
  const pieceInput = page.locator("#piece-input");
  const confirm = page.getByRole("button", { name: "Confirmer la pose" });
  await pieceInput.setInputFiles(await makePhoto(page));
  await page.getByRole("button", { name: "Rechercher sur le puzzle" }).click();
  await confirm.click();
  await expect(page.getByText("1 pièce confirmée", { exact: true })).toBeVisible();

  await pieceInput.setInputFiles(await makePhoto(page, { angle: 0.35 }));
  await page.getByRole("button", { name: "Placer à la main" }).click();
  const active = page.getByRole("group", { name: "Déplacer la pièce" });
  await active.scrollIntoViewIfNeeded();
  const mobile = info.project.name === "mobile";
  const start = await center(active);
  await drag(page, start, { x: start.x + 30, y: start.y + 20 }, mobile);
  const moved = await renderedPose(active);
  expect(moved.x).toBeGreaterThan(50);
  expect(moved.y).toBeGreaterThan(50);

  const rotateHandle = page.getByRole("button", { name: "Tourner la pièce" });
  await rotateHandle.scrollIntoViewIfNeeded();
  const rotationCenter = await center(active);
  const rotate = await center(rotateHandle);
  const rotationOffset = { x: rotate.x - rotationCenter.x, y: rotate.y - rotationCenter.y };
  const turn = Math.PI / 3;
  await drag(page, rotate, {
    x: rotationCenter.x + rotationOffset.x * Math.cos(turn) - rotationOffset.y * Math.sin(turn),
    y: rotationCenter.y + rotationOffset.x * Math.sin(turn) + rotationOffset.y * Math.cos(turn),
  }, mobile);
  expect((await renderedPose(active)).angle).toBeCloseTo(turn, 1);
  const resizeHandle = page.getByRole("button", { name: "Redimensionner la pièce" });
  await resizeHandle.scrollIntoViewIfNeeded();
  const resizeCenter = await center(active);
  const resize = await center(resizeHandle);
  await drag(page, resize, {
    x: resizeCenter.x + (resize.x - resizeCenter.x) * 1.3,
    y: resizeCenter.y + (resize.y - resizeCenter.y) * 1.3,
  }, mobile);
  expect((await renderedPose(active)).width / moved.width).toBeCloseTo(1.3, 1);

  await active.press("Shift+ArrowLeft");
  expect((await renderedPose(active)).x).toBeCloseTo(moved.x - 100 * 10 / 750, 3);
  const angle = page.getByRole("textbox", { name: "Angle (°)" });
  const size = page.getByRole("textbox", { name: "Taille (%)" });
  for (const [field, input, committed] of [[angle, "241,25", "241,25"], [size, "67.5", "67,5"]] as const) {
    await field.fill(input);
    await active.scrollIntoViewIfNeeded();
    await expect(field).toBeFocused();
    const from = await center(active);
    const before = await renderedPose(active);
    await drag(page, from, { x: from.x + 18, y: from.y - 12 }, mobile);
    await expect(field).not.toBeFocused();
    await expect(field).toHaveValue(committed);
    expect((await renderedPose(active)).x).toBeGreaterThan(before.x);
  }
  await expect(angle).toHaveValue("241,25");
  await expect(size).toHaveValue("67,5");
  const incomingPose = await renderedPose(active);

  const historyFirst = page.getByRole("button", { name: "Pièce 1", exact: true });
  await historyFirst.click();
  await expect(historyFirst).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByAltText("Pièce confirmée")).toHaveCount(0);
  await angle.fill("37,5");
  await angle.press("Enter");
  await page.getByRole("button", { name: "Voir les propositions" }).click();
  await page.getByRole("button", { name: "Suivant" }).click();
  await expect(page.getByText("Très incertain")).toBeVisible();
  await page.getByRole("button", { name: "Reprendre mon ajustement" }).click();
  await expect(angle).toHaveValue("37,5");
  await expect(page.getByRole("button", { name: "Précédent" })).toBeEnabled();

  await page.getByRole("button", { name: "Reprendre la nouvelle pièce" }).click();
  expect(await renderedPose(active)).toEqual(incomingPose);
  await confirm.click();
  await expect(page.getByText("2 pièces confirmées", { exact: true })).toBeVisible();

  const onBoard = page.getByRole("button", { name: "Modifier la pièce 1 sur le puzzle" });
  await onBoard.click();
  await expect(angle).toHaveValue("37,5");
  await page.screenshot({ path: info.outputPath("atelier-retouche.png"), fullPage: true, animations: "disabled" });
  await page.getByRole("button", { name: "Enregistrer la pose" }).click();
  await expect(onBoard).toBeVisible();
  await page.reload();
  await expect(page.getByText("2 pièces confirmées", { exact: true })).toBeVisible();
  expect((await renderedPose(onBoard)).angle).toBeCloseTo(37.5 * Math.PI / 180, 5);
  await expect(historyFirst).toHaveCount(1);

  await page.getByRole("button", { name: "Pièce 2", exact: true }).click();
  await page.getByRole("button", { name: "Rechercher des propositions" }).click();
  await page.getByRole("button", { name: "Revenir à la pose enregistrée" }).click();
  expect(await renderedPose(active)).toEqual(incomingPose);
});

test("seule une nouvelle image valide et confirmée remplace le puzzle", async ({ page }) => {
  await workerFixture(page, fixture.slice(0, 1));
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Commencer" })).toBeEnabled();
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
  await expect(page.getByRole("button", { name: "Commencer" })).toBeEnabled();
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
  await page.getByRole("button", { name: "Placer à la main" }).click();
  await page.getByRole("button", { name: "Confirmer la pose" }).click();
  await expect(page.getByText("1 pièce confirmée", { exact: true })).toBeVisible();
  await page.locator("#piece-input").setInputFiles(await makePhoto(page, { angle: 0.34 }));
  await expect(search).toBeEnabled();
});

test("les détails d’une recherche indisponible restent dans la console", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (message) => { if (message.type() === "error") errors.push(message.text()); });
  await page.context().route("**/models/flexglue-mobile.json", (route) => route.fulfill({ status: 404 }));
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Commencer" })).toBeEnabled();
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

test.describe("navigateur configuré en espagnol", () => {
  test.use({ locale: "es-MX" });

  test("détecte la langue du navigateur et mémorise le choix au clavier", async ({ page, context }, info) => {
    const errors: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await page.goto("/");
    const picker = page.getByRole("combobox");
    const importImage = page.getByRole("button", { name: "Empezar" });
    await expect(importImage).toBeEnabled();
    await expect(page.locator("html")).toHaveAttribute("lang", "es");
    await expect(picker).toHaveAccessibleName("Idioma");
    await expect(picker).toHaveValue("es");
    await expect(picker.getByRole("option")).toHaveText(["Français", "English", "Español"]);
    const license = page.getByRole("link", { name: "Licencia de PieceSpot" });
    const notices = page.getByRole("link", { name: "Licencias de terceros" });
    await expect(license).toHaveAttribute("href", "/legal/LICENSE.txt");
    await expect(notices).toHaveAttribute("href", "/legal/THIRD_PARTY_NOTICES.txt");
    const licenseResponse = await page.request.get("/legal/LICENSE.txt");
    await expect(licenseResponse).toBeOK();
    expect(await licenseResponse.text()).toContain("PieceSpot Source Available License 1.0");
    const noticesResponse = await page.request.get("/legal/THIRD_PARTY_NOTICES.txt");
    await expect(noticesResponse).toBeOK();
    expect(await noticesResponse.text()).toContain("ONNX Runtime Web");
    expect(await context.cookies()).toHaveLength(0);
    await page.screenshot({ path: info.outputPath("selecteur-espagnol.png") });

    await picker.focus();
    await page.keyboard.press("Tab");
    await expect(importImage).toBeFocused();
    await page.keyboard.press("Tab");
    if (info.project.name === "desktop") {
      await expect(page.getByRole("button", { name: "Pausar la demostración" })).toBeFocused();
      await page.keyboard.press("Tab");
    }
    await expect(license).toBeFocused();
    await page.keyboard.press("Tab");
    await expect(notices).toBeFocused();
    await picker.focus();
    await page.keyboard.press("Home");
    await expect(picker).toHaveValue("fr");
    await expect(page.getByRole("heading", { name: /Chaque pièce/ })).toBeVisible();
    await expect(page.getByRole("link", { name: "Licence PieceSpot" })).toBeVisible();
    await expect(page.getByRole("link", { name: "Licences tierces" })).toBeVisible();
    const saved = (await context.cookies()).find(({ name }) => name === localeCookieName);
    expect(saved).toMatchObject({ value: "fr", path: "/", sameSite: "Lax" });
    expect(saved?.expires).toBeGreaterThan(Date.now() / 1000 + 364 * 86400);

    await page.reload();
    await expect(picker).toHaveValue("fr");
    await expect(page.locator("html")).toHaveAttribute("lang", "fr");
    const otherTab = await context.newPage();
    await otherTab.goto("/404.html");
    await expect(otherTab.getByRole("heading", { name: "Cette page est introuvable" })).toBeVisible();
    await otherTab.getByRole("combobox", { name: "Langue" }).selectOption("es");
    await expect(otherTab.getByRole("heading", { name: "Página no encontrada" })).toBeVisible();
    await otherTab.getByRole("link", { name: "Volver a PieceSpot" }).click();
    await expect(otherTab.getByRole("heading", { name: /Cada pieza/ })).toBeVisible();
    expect(errors).toEqual([]);
  });
});

test.describe("navigateur configuré dans une langue non prise en charge", () => {
  test.use({ locale: "de-DE" });

  test("utilise l’anglais puis applique le choix même si le cookie est bloqué", async ({ page, context, baseURL }) => {
    if (!baseURL) throw new Error("Origine du serveur statique manquante.");
    await context.addCookies([{ name: localeCookieName, value: "de", url: baseURL }]);
    await page.goto("/");
    const picker = page.getByRole("combobox");
    await expect(page.locator("html")).toHaveAttribute("lang", "en");
    await expect(page.getByRole("heading", { name: /Every piece/ })).toBeVisible();
    await expect(page.getByRole("link", { name: "PieceSpot license" })).toBeVisible();
    await expect(page.getByRole("link", { name: "Third-party notices" })).toBeVisible();
    await expect(picker).toHaveValue("en");

    await page.addInitScript(() => {
      Object.defineProperty(document, "cookie", {
        get() { throw new DOMException("Cookies bloqués", "SecurityError"); },
        set() { throw new DOMException("Cookies bloqués", "SecurityError"); },
      });
    });
    await page.reload();
    await expect(page.getByRole("button", { name: "Get started" })).toBeEnabled();
    await picker.selectOption("es");
    await expect(page.locator("html")).toHaveAttribute("lang", "es");
    await expect(page.getByRole("heading", { name: /Cada pieza/ })).toBeVisible();
  });
});

test("traduit les messages en cours et conserve la pose lors du changement de langue", async ({ page }) => {
  await workerFixture(page, fixture, 60_000);
  await page.goto("/");
  const picker = page.getByRole("combobox");
  await expect(page.getByRole("button", { name: "Commencer" })).toBeEnabled();
  const notice = page.getByRole("main").getByRole("alert");
  await page.locator("#reference-input").setInputFiles({ name: "illisible.jpg", mimeType: "image/jpeg", buffer: Buffer.from("bad") });
  await expect(notice).toHaveText("Impossible de lire cette image. Essayez une autre photo.");
  await picker.selectOption("es");
  await expect(notice).toHaveText("No se pudo leer esta imagen. Prueba con otra foto.");

  await page.locator("#reference-input").setInputFiles(referencePath);
  await expect(page.getByAltText("Imagen de referencia del rompecabezas")).toBeVisible();
  await expect(page.getByText("0 piezas confirmadas", { exact: true })).toBeVisible();
  await page.locator("#piece-input").setInputFiles(await makePhoto(page));
  await page.getByRole("button", { name: "Colocar a mano" }).click();
  const placement = page.locator(".piece-overlay.editable");
  const manual = await renderedPose(placement);
  await page.getByRole("button", { name: "Buscar en el rompecabezas" }).click();
  await expect(page.getByRole("progressbar", { name: "Cargando la búsqueda" })).toHaveAttribute("value", "1900000");

  await picker.selectOption("en");
  await expect(page.getByRole("progressbar", { name: "Loading the search" })).toHaveAttribute("value", "1900000");
  await page.getByRole("button", { name: "Stop search" }).click();
  await expect(page.getByText("Search stopped.")).toBeVisible();
  expect(await renderedPose(placement)).toEqual(manual);

  await picker.selectOption("fr");
  await expect(page.getByText("Recherche arrêtée.")).toBeVisible();
  await page.getByRole("button", { name: "Confirmer la pose" }).click();
  await expect(page.getByText("Pose enregistrée.")).toBeVisible();
  await picker.selectOption("en");
  await expect(page.getByText("Placement saved.")).toBeVisible();
  await page.reload();
  await expect(page.getByText("1 piece confirmed", { exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Edit piece 1 on the puzzle" })).toBeVisible();
});
