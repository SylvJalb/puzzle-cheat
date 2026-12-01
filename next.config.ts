import type { NextConfig } from "next";

export default {
  output: "export",
  trailingSlash: true,
  devIndicators: false,
  experimental: { useTypeScriptCli: false },
} satisfies NextConfig;
