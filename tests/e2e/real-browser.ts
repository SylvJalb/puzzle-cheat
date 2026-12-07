import { execFileSync } from "node:child_process";
import { test as base, type Page } from "@playwright/test";
import { localeCookieName } from "../../src/i18n/locale";

type Workbench = { page: Page; origin: string };

function adb(...args: string[]) {
  const target = process.env.ANDROID_SERIAL ? ["-s", process.env.ANDROID_SERIAL] : ["-d"];
  return execFileSync("adb", [...target, ...args], { encoding: "utf8", timeout: 10_000 }).trim();
}

export const test = base.extend<{ workbench: Workbench }>({
  workbench: async ({ playwright, baseURL }, runTest, info) => {
    if (!baseURL) throw new Error("Origine du serveur statique manquante.");
    if (info.project.name !== "android-usb") {
      const browser = await playwright.chromium.launch({ channel: "chromium", ...info.project.use.launchOptions });
      try {
        const page = await browser.newPage({ viewport: info.project.use.viewport, locale: info.project.use.locale });
        await runTest({ page, origin: baseURL });
      } finally {
        await browser.close();
      }
      return;
    }

    try {
      adb("get-state");
    } catch (cause) {
      throw new Error("Connectez et autorisez le téléphone Android via ADB.", { cause });
    }
    const prop = (key: string) => adb("shell", "getprop", key);
    const device = { model: prop("ro.product.model"), soc: prop("ro.soc.model"), android: prop("ro.build.version.release") };
    if (!device.model || prop("ro.kernel.qemu") === "1" || prop("ro.boot.qemu") === "1"
      || /ranchu|goldfish/.test(prop("ro.hardware")) || /emulator|sdk_gphone/i.test(device.model)) {
      throw new Error("Le chronométrage Android exige un téléphone physique identifié par ADB.");
    }
    const localPort = adb("forward", "tcp:0", "localabstract:chrome_devtools_remote");
    try {
      const browser = await playwright.chromium.connectOverCDP(`http://127.0.0.1:${localPort}`, {
        noDefaults: true, isLocal: false, timeout: 10_000,
      });
      try {
        // A fresh device-side origin isolates this test's storage and HTTP cache from other tabs.
        const port = adb("reverse", "tcp:0", `tcp:${new URL(baseURL).port}`);
        try {
          const origin = `http://127.0.0.1:${port}`;
          const context = browser.contexts()[0];
          const page = await context.newPage();
          let ownsDatabase = false;
          try {
            await page.bringToFront();
            // This static page shares the origin and never opens the puzzle database.
            await page.goto(`${origin}/404.html`);
            ownsDatabase = await page.evaluate(async () => !(await indexedDB.databases()).some((db) => db.name === "puzzle-cheat"));
            if (!ownsDatabase) throw new Error("Cette origine contient déjà un puzzle. Relancez le test sur un port libre.");
            // Cookies on the physical browser are shared across localhost ports.
            await page.addInitScript((name) => {
              const cookie = Object.getOwnPropertyDescriptor(Document.prototype, "cookie")!;
              Object.defineProperty(document, "cookie", {
                get: () => `${name}=fr; ${cookie.get!.call(document)}`,
                set: (value: string) => cookie.set!.call(document, value),
              });
            }, localeCookieName);
            const environment = await page.evaluate(() => ({
              userAgent: navigator.userAgent, cores: navigator.hardwareConcurrency, isolated: crossOriginIsolated,
            }));
            if (!/Android/i.test(environment.userAgent)) throw new Error("Chrome Android requis.");
            const report = { ...device, chrome: browser.version(), ...environment };
            console.log("Téléphone USB", JSON.stringify(report));
            await info.attach("appareil.json", { body: JSON.stringify(report), contentType: "application/json" });
            await runTest({ page, origin });
          } finally {
            try {
              if (ownsDatabase) {
                const cdp = await context.newCDPSession(page);
                await cdp.send("IndexedDB.enable");
                await cdp.send("IndexedDB.deleteDatabase", { securityOrigin: origin, databaseName: "puzzle-cheat" });
              }
            } finally {
              await page.close();
            }
          }
        } finally {
          adb("reverse", "--remove", `tcp:${port}`);
        }
      } finally {
        await browser.close(); // Detach the CDP transport from the running Chrome.
      }
    } finally {
      adb("forward", "--remove", `tcp:${localPort}`);
    }
  },
});
