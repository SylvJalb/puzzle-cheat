export const languageNames = {
  fr: "Français",
  en: "English",
  es: "Español",
};

export type Locale = keyof typeof languageNames;

export const defaultLocale: Locale = "en";
export const localeCookieName = "piecespot_locale";

export function isLocale(value: string): value is Locale {
  return Object.hasOwn(languageNames, value);
}

export function resolveLocale(cookies: string, languages?: readonly string[], language?: string): Locale {
  const prefix = `${localeCookieName}=`;
  const saved = cookies.split(";").map((cookie) => cookie.trim())
    .find((cookie) => cookie.startsWith(prefix))?.slice(prefix.length);
  if (saved && isLocale(saved)) return saved;

  for (const tag of languages?.length ? languages : [language ?? ""]) {
    const [primary] = tag.toLowerCase().split("-");
    if (isLocale(primary)) return primary;
  }
  return defaultLocale;
}

export function localeCookie(locale: Locale, secure: boolean) {
  return `${localeCookieName}=${locale}; Path=/; Max-Age=31536000; SameSite=Lax${secure ? "; Secure" : ""}`;
}
