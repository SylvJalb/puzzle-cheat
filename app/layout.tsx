import type { Metadata } from "next";
import type { ReactNode } from "react";
import { defaultLocale } from "../src/i18n/locale";
import { LocaleProvider } from "../src/ui/locale-provider";
import "./styles.css";
import "./landing.css";

export const metadata: Metadata = {
  title: "PieceSpot",
  description: "Find where a jigsaw puzzle piece fits, right on your device.",
  metadataBase: new URL("https://piecespot.com"),
  alternates: { canonical: "/" },
  icons: { icon: "data:," },
};

export default function Layout({ children }: { children: ReactNode }) {
  return <html lang={defaultLocale}><body><LocaleProvider>{children}</LocaleProvider></body></html>;
}
