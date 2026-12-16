"use client";

import Link from "next/link";
import { Brand } from "../src/ui/brand";
import { LanguageSelect, useLocale } from "../src/ui/locale-provider";

export default function NotFound() {
  const { messages: { notFound } } = useLocale();
  return <>
    <header className="masthead">
      <Brand />
    </header>
    <main className="workbench">
      <section className="guide">
        <h1>{notFound.title}</h1>
        <p><Link className="text-button" href="/">{notFound.back}</Link></p>
      </section>
    </main>
    <LanguageSelect />
  </>;
}
