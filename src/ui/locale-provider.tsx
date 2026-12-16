"use client";

import { createContext, useContext, useEffect, useMemo, useState, useSyncExternalStore, type ReactNode } from "react";
import { defaultLocale, isLocale, languageNames, localeCookie, resolveLocale, type Locale } from "../i18n/locale";
import { catalogs, type Messages } from "../i18n/messages";

const LocaleContext = createContext<{
  locale: Locale;
  chooseLanguage: (value: string) => void;
  messages: Messages;
  numbers: Intl.NumberFormat;
  plurals: Intl.PluralRules;
} | null>(null);

function readBrowserLocale() {
  let cookies = "";
  try {
    cookies = document.cookie;
  } catch {
    // Browser language is still available when cookie access is blocked.
  }
  return resolveLocale(cookies, navigator.languages, navigator.language);
}

function subscribeToLanguageChange(callback: () => void) {
  window.addEventListener("languagechange", callback);
  return () => window.removeEventListener("languagechange", callback);
}

export function LocaleProvider({ children }: { children: ReactNode }) {
  const detected = useSyncExternalStore(subscribeToLanguageChange, readBrowserLocale, () => defaultLocale);
  const [picked, setPicked] = useState<Locale>();
  const locale = picked ?? detected;
  const context = useMemo(() => ({
    locale,
    chooseLanguage(value: string) {
      if (!isLocale(value)) return;
      setPicked(value);
      try {
        document.cookie = localeCookie(value, location.protocol === "https:");
      } catch {
        // The selected language stays active for this page.
      }
    },
    messages: catalogs[locale],
    numbers: new Intl.NumberFormat(locale, { maximumFractionDigits: 2, useGrouping: false }),
    plurals: new Intl.PluralRules(locale),
  }), [locale]);

  useEffect(() => {
    document.documentElement.lang = locale;
  }, [locale]);

  return <LocaleContext value={context}>{children}</LocaleContext>;
}

export function LanguageSelect() {
  const { messages, locale, chooseLanguage } = useLocale();
  return <select className="language-select" aria-label={messages.language} value={locale}
    onChange={(event) => chooseLanguage(event.currentTarget.value)}>
    {Object.entries(languageNames).map(([code, name]) =>
      <option key={code} value={code} lang={code}>{name}</option>)}
  </select>;
}

export function useLocale() {
  const context = useContext(LocaleContext);
  if (!context) throw new Error("LocaleProvider is missing");
  return context;
}
