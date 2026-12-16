import { defineConfig, devices } from "@playwright/test";

const port = process.env.PORT ?? "4174";
const baseURL = `http://127.0.0.1:${port}`;

export default defineConfig({
  testDir: "./tests/e2e",
  workers: 1,
  use: { baseURL, locale: "fr-FR" },
  webServer: {
    command: "node scripts/serve.mjs --qa",
    url: baseURL,
    env: { PORT: port },
    reuseExistingServer: !process.env.CI,
  },
  projects: [
    { name: "desktop", testMatch: ["workbench.spec.ts", "landing.spec.ts"], use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 1000 } } },
    { name: "mobile", testMatch: ["workbench.spec.ts", "landing.spec.ts"], use: { ...devices["Pixel 7"], reducedMotion: "reduce" } },
    ...(process.env.FLEXGLUE_ANDROID === "1" ? [{ name: "android-usb", testMatch: "flexglue.spec.ts" }] : []),
    ...(process.env.FLEXGLUE_CORPUS === "1" ? [{ name: "corpus", testMatch: "matching-corpus.spec.ts" }] : []),
    {
      name: "flexglue", testMatch: "flexglue.spec.ts",
      use: {
        channel: "chromium", viewport: { width: 1440, height: 1000 },
        launchOptions: { args: process.env.FLEXGLUE_SOFTWARE_GPU ? ["--enable-unsafe-webgpu", "--use-angle=swiftshader"] : [] },
      },
    },
  ],
});
