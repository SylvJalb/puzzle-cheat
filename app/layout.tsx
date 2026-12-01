import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./styles.css";

export const metadata: Metadata = {
  title: "Puzzle Cheat",
  description: "L’atelier pour retrouver la place d’une pièce de puzzle, sur votre appareil.",
  icons: { icon: "data:," },
};

export default function Layout({ children }: { children: ReactNode }) {
  return <html lang="fr"><body>{children}</body></html>;
}
