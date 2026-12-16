import { expect, test, type Page } from "@playwright/test";
import { makePhoto, referencePath } from "./photos";

async function start(page: Page) {
  const chooser = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Commencer" }).click();
  return chooser;
}

test("première visite, annulation, import, retour à la démo et reprise du puzzle", async ({ page }) => {
  const requests: string[] = [];
  page.context().on("request", request => requests.push(`${request.method()} ${request.url()}`));
  await page.goto("/");
  const title = page.getByRole("heading", { name: "Chaque pièce à sa place." });
  const button = page.getByRole("button", { name: "Commencer" });
  await expect(title).toBeVisible();
  await expect(button).toBeInViewport();
  await expect(page.getByText("100 % gratuit")).toBeVisible();
  await expect(page.getByText(/Vos photos ne sont jamais envoyées à un serveur/)).toBeVisible();
  await expect(page.locator("input[capture]")).toHaveCount(0);

  await (await start(page)).setFiles([]);
  await expect(button).toBeEnabled();
  await expect(page.getByRole("main").getByRole("alert")).toHaveCount(0);
  await (await start(page)).setFiles({ name: "vide.jpg", mimeType: "image/jpeg", buffer: Buffer.from("bad") });
  await expect(page.getByRole("main").getByRole("alert")).toContainText("Impossible de lire cette image");
  await expect(title).toBeVisible();
  await (await start(page)).setFiles(referencePath);

  const heading = page.getByRole("heading", { name: "Image de référence" });
  await expect(heading).toBeFocused();
  await expect(page.getByRole("figure")).toHaveCount(0);
  await page.locator("#piece-input").setInputFiles(await makePhoto(page));
  await page.getByRole("button", { name: "Placer à la main" }).click();
  const editable = page.getByRole("group", { name: "Déplacer la pièce" });
  await editable.press("Shift+ArrowRight");
  const pose = await editable.evaluate(element => element.style.cssText);
  await page.getByRole("button", { name: /Revoir la démo/ }).click();
  await expect(title).toBeFocused();
  await expect(button).toHaveCount(0);
  await page.getByRole("button", { name: "Reprendre mon puzzle" }).press("Enter");
  await expect(heading).toBeFocused();
  expect(await editable.evaluate(element => element.style.cssText)).toBe(pose);
  await page.getByRole("button", { name: "Confirmer la pose" }).click();
  await expect(page.getByText("1 pièce confirmée", { exact: true })).toBeVisible();
  await page.reload();
  await expect(page.getByAltText("Pièce confirmée")).toBeVisible();
  await expect(title).toHaveCount(0);
  expect(requests.some(url => /\/(models|inference)\//.test(url))).toBe(false);
  expect(requests.every(url => url.startsWith(`GET ${new URL(page.url()).origin}/`) || url.startsWith("GET blob:"))).toBe(true);
});

test("l’animation montre les trois poses, boucle et respecte la pause et la réduction des animations", async ({ page }, info) => {
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.goto("/");
  const scene = page.getByRole("img", { name: /trois pièces/ });
  const pause = page.getByRole("button", { name: "Mettre la démo en pause" });
  await expect(scene).toBeVisible();
  await expect.poll(() => scene.evaluate(root => root.getAnimations({ subtree: true }).length)).toBeGreaterThan(0);
  await pause.press("Space");
  await expect.poll(() => scene.evaluate(root => root.getAnimations({ subtree: true }).every(a => a.playState === "paused"))).toBe(true);

  // Seek the real animation clock instead of waiting for screenshots to land on a frame.
  const seek = (ms: number) => scene.evaluate((root, time) => {
    root.getAnimations({ subtree: true }).forEach(animation => { animation.currentTime = time; });
  }, ms);
  await seek(1650);
  await page.screenshot({ path: info.outputPath("demo-photo.png"), fullPage: true });
  for (const [index, id] of ["beacon", "boat", "pine"].entries()) {
    const piece = scene.locator(`[data-layer="${id}"]`);
    await seek(2300 + index * 2500);
    await expect(piece.locator('[data-layer="outline"]')).toHaveCSS("opacity", "1");
    expect(await piece.evaluate(el => new DOMMatrix(getComputedStyle(el).transform).e)).toBeLessThan(-80);
    await seek(3600 + index * 2500);
    await expect(piece).toHaveCSS("opacity", "1");
    // Measure the silhouettes without the different decorative stroke widths.
    const recess = scene.locator(`[data-layer="cuts"] use[href="#${id}-shape"]`);
    const face = piece.locator('[data-layer="outline"]');
    const rect = (el: Element) => el.getBoundingClientRect().toJSON();
    expect(await face.evaluate(rect)).toEqual(await recess.evaluate(rect));
  }
  await seek(9620);
  await page.screenshot({ path: info.outputPath("demo-placements.png"), fullPage: true });
  await seek(10_600);
  await expect(scene.locator('[data-layer="beacon"]')).toHaveCSS("opacity", "0");
  await expect(scene.locator('[data-layer="gallery"]')).toHaveCSS("opacity", "1");
  await page.getByRole("button", { name: "Lire la démo" }).press("Enter");
  await expect.poll(() => scene.evaluate(root => root.getAnimations({ subtree: true }).every(a => a.playState === "running"))).toBe(true);

  await page.emulateMedia({ reducedMotion: "reduce" });
  await expect(pause).toBeHidden();
  await expect.poll(() => scene.evaluate(root => root.getAnimations({ subtree: true }).length)).toBe(0);
  await expect(scene).toBeVisible();
  await expect(scene.locator('[data-layer="beacon"]')).toHaveCSS("opacity", "1");
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test("l’accueil explique quand le navigateur empêche l’accès au puzzle", async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(window, "indexedDB", {
      get() { throw new DOMException("Stockage bloqué", "SecurityError"); },
    });
  });
  await page.goto("/");
  await expect(page.getByRole("main").getByRole("alert")).toContainText("Impossible d’ouvrir votre puzzle");
  await expect(page.getByRole("button", { name: "Commencer" })).toBeDisabled();
  await expect(page.getByRole("img", { name: /trois pièces/ })).toBeVisible();
});

test("le puzzle d’un autre onglet reste intact si l’accueil est resté ouvert", async ({ page, context }) => {
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Commencer" })).toBeEnabled();
  const other = await context.newPage();
  await other.goto("/");
  await (await start(other)).setFiles(referencePath);
  await expect(other.getByAltText("Image de référence du puzzle")).toBeVisible();
  await (await start(page)).setFiles(referencePath);
  await expect(page.getByRole("main").getByRole("alert")).toContainText("Le puzzle a changé dans un autre onglet");
  await page.reload();
  await expect(page.getByAltText("Image de référence du puzzle")).toBeVisible();
});
