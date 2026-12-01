import { readFile } from "node:fs/promises";
import type { Page } from "@playwright/test";

export const referencePath = "puzzle_image.jpg";

export async function makeRepeatedReference(page: Page) {
  const reference = (await readFile(referencePath)).toString("base64");
  const png = await page.evaluate(async (reference) => {
    const image = new Image();
    image.src = `data:image/jpeg;base64,${reference}`;
    await image.decode();
    const canvas = document.createElement("canvas");
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    const context = canvas.getContext("2d")!;
    context.drawImage(image, 0, 0);
    for (const [x, y] of [[220, 320], [540, 740]]) {
      context.drawImage(image, 320, 420, 200, 200, x - 100, y - 100, 200, 200);
    }
    return canvas.toDataURL("image/png").split(",")[1];
  }, reference);
  return { name: "reference-motif-repete.png", mimeType: "image/png", buffer: Buffer.from(png, "base64") };
}

export async function makePhoto(page: Page, options: {
  x?: number; y?: number; width?: number; height?: number; angle?: number; magnification?: number;
  empty?: boolean; perspective?: number; brightness?: number;
} = {}, sourcePath = referencePath) {
  const reference = (await readFile(sourcePath)).toString("base64");
  const png = await page.evaluate(async ({ reference, options }) => {
    const {
      x = 420, y = 520, width = 148, height = 118, angle = -0.48, magnification = 1.35, empty = false, perspective = 0,
    } = options;
    const image = new Image();
    image.src = `data:image/jpeg;base64,${reference}`;
    await image.decode();
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 336;
    const context = canvas.getContext("2d")!;
    context.fillStyle = "#eb28d3";
    context.fillRect(0, 0, canvas.width, canvas.height);
    if (!empty) {
      context.translate(canvas.width / 2, canvas.height / 2);
      context.rotate(angle);
      context.scale(magnification, magnification);
      context.beginPath();
      context.roundRect(-width / 2, -height / 2, width, height, 12);
      context.ellipse(0, -height / 2, 15, 11, 0, 0, Math.PI * 2);
      context.ellipse(0, height / 2, 15, 11, 0, 0, Math.PI * 2);
      context.clip();
      if (options.brightness !== undefined) context.filter = `brightness(${options.brightness})`;
      context.drawImage(image, x - (width + 4) / 2, y - (height + 24) / 2, width + 4, height + 24,
        -(width + 4) / 2, -(height + 24) / 2, width + 4, height + 24);
    }
    if (perspective) {
      const warped = document.createElement("canvas");
      warped.width = warped.height = canvas.width;
      const warp = warped.getContext("2d")!;
      warp.fillStyle = "#eb28d3";
      warp.fillRect(0, 0, warped.width, warped.height);
      const center = canvas.height / 2;
      for (let dy = 0; dy < warped.height; dy++) {
        const ratio = 1 - perspective * (dy - center) / center;
        const sy = center + (dy - center) / ratio;
        if (sy >= 0 && sy < canvas.height - 1) {
          warp.drawImage(canvas, 0, sy, canvas.width, 1, center * (1 - ratio), dy, canvas.width * ratio, 1);
        }
      }
      return warped.toDataURL("image/png").split(",")[1];
    }
    return canvas.toDataURL("image/png").split(",")[1];
  }, { reference, options });
  return { name: "piece.png", mimeType: "image/png", buffer: Buffer.from(png, "base64") };
}
