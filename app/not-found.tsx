"use client";

import Link from "next/link";
import { useLocale } from "../src/ui/locale-provider";

export default function NotFound() {
  const { messages: { notFound } } = useLocale();
  return <>
    <header className="masthead">
      <div className="wordmark"><span className="brand-mark" aria-hidden="true" />PieceSpot</div>
    </header>
    <main className="workbench">
      <section className="guide">
        <h1>{notFound.title}</h1>
        <p><Link className="text-button" href="/">{notFound.back}</Link></p>
      </section>
    </main>
  </>;
}
