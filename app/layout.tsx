import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./styles.css";

export const metadata: Metadata = {
  title: "PieceSpot",
  description: "L’atelier pour retrouver la place d’une pièce de puzzle, sur votre appareil.",
  metadataBase: new URL("https://piecespot.com"),
  alternates: { canonical: "/" },
  icons: { icon: "data:," },
};

export default function Layout({ children }: { children: ReactNode }) {
  return <html lang="fr"><body>{children}</body></html>;
}
